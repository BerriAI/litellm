import asyncio
import base64
import contextlib
import copy
import contextvars
import datetime
import functools
import gc
import importlib.abc
import inspect
import io
import itertools
import json
import logging
import os
import queue
import sys
import threading
import time
import traceback
import tracemalloc
import types
import uuid
import wave
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime as datetime_standard_logging
from datetime import datetime as datetime_unit_test
from datetime import datetime as dt_object
from importlib import metadata
from importlib.machinery import ModuleSpec
from io import BytesIO
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import ClassVar, Final, List, Literal, Optional, TypeAlias, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio
import respx
from mcp.types import AudioContent, CallToolResult, ImageContent, TextContent
from openai import AsyncOpenAI
from openai import BadRequestError as OpenAIBadRequestError
from openai._legacy_response import HttpxBinaryResponseContent
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pydantic import BaseModel, TypeAdapter

import litellm
from litellm import _logging as litellm_logger_settings
from litellm._internal_context import current_request_parent_otel_span, in_post_response_phase
from litellm._logging import format_base64_size, session_id_var, trace_id_var, verbose_logger
from litellm._service_logger import ServiceLogging
from litellm._version import version as litellm_version
from litellm.caching.caching import Cache, DualCache
from litellm.constants import (
    FAILED_PROMPT_TOKEN_ESTIMATE_KEY,
    KUBERNETES_POD_ROUTING_KEY,
    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL,
    LOGGING_WORKER_MAX_TIME_PER_COROUTINE,
    REDACTED_BY_LITELLM,
    REDACTED_HEADER_VALUE,
    SENTRY_PII_DENYLIST,
)
from litellm.cost.ocr.calculator import ocr_batch_cost
from litellm.files.streaming import FileContentStreamingResponse
from litellm.integrations.arize.arize import ArizeLogger
from litellm.integrations.athina import AthinaLogger
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import Abort, CallContext, CustomLoggerV2, Field, Hook, OptOutBy, Patch, on
from litellm.integrations.custom_logger_v2.call import CallFacts
from litellm.integrations.custom_logger_v2.host import V2Outcome, get_dispatcher
from litellm.integrations.custom_logger_v2.offpath import InProcessSink
from litellm.integrations.custom_logger_v2.selection import RequestSelection, Selection
from litellm.integrations.custom_prompt_management import CustomPromptManagement
from litellm.integrations.opentelemetry import OpenTelemetry
from litellm.integrations.otel.logger import OpenTelemetryV2
from litellm.integrations.prompt_cache_alerts.detector import PromptCacheAlertLogger
from litellm.litellm_core_utils import litellm_logging, streaming_handler, thread_pool_executor
from litellm.litellm_core_utils.litellm_logging import (
    BilledRoundsSpend,
    Logging,
    StandardLoggingPayloadSetup,
    _extract_response_obj_and_hidden_params,
    _get_status_fields,
    get_standard_logging_object_payload,
    set_callbacks,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.litellm_core_utils.llm_response_utils.response_metadata import update_response_metadata
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.token_counter import token_counter
from litellm.llms.anthropic.messages.native.handler import anthropic_messages as python_anthropic_messages
from litellm.llms.base_llm.ocr.transformation import OCRUsageInfo
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.custom_llm import CustomLLM, CustomLLMError
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.hooks.cache_control_check import PROXY_CacheControlCheck
from litellm.proxy.hooks.max_iterations_limiter import PROXY_MaxIterationsHandler
from litellm.proxy.hooks.parallel_request_limiter_v3 import PROXY_MaxParallelRequestsHandler_v3
from litellm.proxy.hooks.parallel_request_limiter_v3_native import ParallelRequestLimiterNativeLogger
from litellm.proxy.mcp_server.operations import fire_mcp_tool_call_failure_logging
from litellm.proxy.types_utils.utils import get_instance_fn
from litellm.proxy.utils import InternalUsageCache
from litellm.types.caching import LiteLLMCacheType
from litellm.types.decisions import DecisionsResponse, DecisionsUsage
from litellm.types.integrations.custom_logger_v2 import LoggedKeyIdentity as V2LoggedKeyIdentity
from litellm.types.integrations.custom_logger_v2 import MetadataKind as V2MetadataKind
from litellm.types.integrations.custom_logger_v2 import Outcome as V2RecordOutcome
from litellm.types.integrations.custom_logger_v2 import Usage as V2Usage
from litellm.types.integrations.custom_logger_v2 import UsageRecord as V2UsageRecord
from litellm.types.llms.openai import (
    AllMessageValues,
    ResponseAPIUsage,
    ResponseCompletedEvent,
    ResponseIncompleteEvent,
    ResponsesAPIResponse,
)
from litellm.types.mcp import MCPPostCallResponseObject
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.rerank import RerankResponse
from litellm.types.utils import (
    CallTypes,
    ChoiceLogprobs,
    CostBreakdown,
    Delta,
    GenericStreamingChunk,
    ImageResponse,
    ImageUsage,
    ImageUsageInputTokensDetails,
    LiteLLMCommonStrings,
    LiteLLMRealtimeStreamLoggingObject,
    ModelResponse,
    ModelResponseStream,
    RebuiltStreamLogprobs,
    StandardCallbackDynamicParams,
    StandardLoggingHiddenParams,
    StandardLoggingMetadata,
    StandardLoggingModelInformation,
    StandardLoggingPayload,
    StreamingChoices,
    TextCompletionResponse,
    Usage,
)
from litellm.vector_stores.main import asearch as vector_store_search
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


@pytest.mark.parametrize("metadata_key", ("metadata", "litellm_metadata"))
def test_free_usage_uses_deployment_metadata_prices(metadata_key: str) -> None:
    obj: Final = Logging(
        model="metadata-free-deployment",
        messages=[],
        stream=True,
        call_type="completion",
        start_time=1.0,
        litellm_call_id="metadata-free",
        function_id="test",
    )
    obj.litellm_params = {metadata_key: {"model_info": {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}}}
    response: Final = ModelResponse(
        model="metadata-free-deployment", usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    )

    assert obj.is_usage_explicitly_free(response) is True


@pytest.mark.parametrize("pricing_source", ("model_info", "token_rates"))
@pytest.mark.parametrize("rate", (0.0, 0.001))
@pytest.mark.parametrize("calculation_failed", (False, True))
def test_per_call_free_prices_override_catalog_unless_pricing_failed(
    monkeypatch: pytest.MonkeyPatch, pricing_source: str, rate: float, calculation_failed: bool
) -> None:
    model: Final = "per-call-free-price-test"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.01, "output_cost_per_token": 0.02},
    )
    obj: Final = Logging(
        model=model,
        messages=[],
        stream=True,
        call_type="completion",
        start_time=1.0,
        litellm_call_id="per-call-free",
        function_id="test",
    )
    obj.litellm_params = {"input_cost_per_token": rate, "output_cost_per_token": rate}
    if pricing_source == "model_info":
        obj.set_per_call_pricing(
            {
                **litellm.get_model_info(model=model, custom_llm_provider="openai"),
                "input_cost_per_token": rate,
                "output_cost_per_token": rate,
            },
            False,
        )
    else:
        obj.custom_cost_per_token = {"input_cost_per_token": rate, "output_cost_per_token": rate}
    if calculation_failed:
        obj.model_call_details["response_cost_failure_debug_information"] = {"error": "pricing failed"}
    response: Final = ModelResponse(model=model, usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))

    assert obj.is_usage_explicitly_free(response) is (rate == 0.0 and not calculation_failed)


class _FailureAttemptRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.payloads: list[StandardLoggingPayload] = []
        self.failure_starts: list[datetime.datetime] = []
        self.successes = 0

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self.successes += 1

    async def async_log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self.payloads.append(cast(StandardLoggingPayload, kwargs["standard_logging_object"]))
        self.failure_starts.append(start_time)


class _EveryFailureAttemptRecorder(_FailureAttemptRecorder):
    logs_every_failed_attempt: ClassVar[bool] = True


class _RateLimitGroupRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.groups: list[object] = []
        self.exceptions: asyncio.Queue[tuple[Exception, object]] = asyncio.Queue()

    async def log_model_group_rate_limit_error(
        self, exception: Exception, original_model_group: object, kwargs: Mapping[str, object]
    ) -> None:
        self.groups.append(original_model_group)
        self.exceptions.put_nowait((exception, kwargs.get("exception")))


@pytest.mark.asyncio
async def test_rate_limit_hook_preserves_metadata_with_non_string_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder: Final = _RateLimitGroupRecorder()
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="rate-limit-group",
        function_id="fn",
    )
    logging_obj.model_call_details["litellm_params"] = {
        "metadata": {"model_group": 123, "model_group_size": 1, 7: "caller value"}
    }

    await logging_obj.special_failure_handlers(
        litellm.RateLimitError("rate limit", model="gpt-4o-mini", llm_provider="openai")
    )

    assert recorder.groups == [123]


@pytest.mark.asyncio
async def test_async_router_rate_limit_callback_gets_the_exception_in_kwargs(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    recorder: Final = _RateLimitGroupRecorder()
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "true")
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "judge",
                "litellm_params": {
                    "model": "openai/judge",
                    "api_key": "fake",
                    "api_base": "https://failure.example/v1",
                },
            }
        ],
        num_retries=0,
    )
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    respx_mock.post("https://failure.example/v1/chat/completions").mock(
        return_value=httpx.Response(429, json={"error": {"message": "slow down"}})
    )

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion("judge", [{"role": "user", "content": "hello"}])

    exception, callback_exception = await asyncio.wait_for(recorder.exceptions.get(), timeout=5)
    assert isinstance(exception, litellm.RateLimitError)
    assert callback_exception is exception


@pytest.mark.asyncio
@pytest.mark.parametrize("dynamic", [True, False])
@pytest.mark.parametrize("omit_start_time", [False, True])
async def test_reused_logging_dispatches_only_opted_in_loggers_for_each_failed_attempt(
    monkeypatch: pytest.MonkeyPatch,
    dynamic: bool,
    omit_start_time: bool,
) -> None:
    normal: Final = _FailureAttemptRecorder()
    telemetry: Final = _EveryFailureAttemptRecorder()
    monkeypatch.setattr(litellm, "_async_failure_callback", [normal] if dynamic else [normal, telemetry])
    start: Final = datetime.datetime(2026, 1, 1)
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="attempts",
        function_id="fn",
        dynamic_async_failure_callbacks=[telemetry] if dynamic else None,
        dynamic_async_success_callbacks=[normal, telemetry],
    )
    error: Final = litellm.ServiceUnavailableError("outage", model="gpt-4o", llm_provider="openai")
    for index in range(3):
        marker: Final = start + datetime.timedelta(seconds=index + 1)
        logging_obj.model_call_details["litellm_params"] = {
            "api_base": f"https://region-{index}.example/v1",
            "custom_llm_provider": "openai",
            "metadata": {},
        }
        logging_obj.model_call_details["api_call_start_time"] = marker
        logging_obj.model_call_details["current_attempt_api_call_start_time"] = marker
        prior_payload: Final = logging_obj.model_call_details.get("standard_logging_object")
        await logging_obj.async_failure_handler(
            error, "trace", None if omit_start_time else marker, marker + datetime.timedelta(seconds=1)
        )
        if index > 0:
            assert logging_obj.model_call_details["standard_logging_object"] is prior_payload
            assert logging_obj.model_call_details["async_failure_logged_attempt"] == start + datetime.timedelta(
                seconds=1
            )
        saved_payload: Final = logging_obj.model_call_details["standard_logging_object"]
        await logging_obj.async_failure_handler(
            error, "trace", None if omit_start_time else marker, marker + datetime.timedelta(seconds=1)
        )
        assert logging_obj.model_call_details["standard_logging_object"] is saved_payload
    await logging_obj.async_success_handler(
        litellm.ModelResponse(model="gpt-4o"), start, start + datetime.timedelta(seconds=5)
    )
    assert [p["api_base"] for p in telemetry.payloads] == [f"https://region-{i}.example/v1" for i in range(3)]
    assert [p["api_base"] for p in normal.payloads] == ["https://region-0.example/v1"]
    assert all(p["status"] == "failure" for p in telemetry.payloads)
    first_start: Final = start if omit_start_time else start + datetime.timedelta(seconds=1)
    assert normal.failure_starts == [first_start]
    assert telemetry.failure_starts == [
        first_start,
        start + datetime.timedelta(seconds=2),
        start + datetime.timedelta(seconds=3),
    ]
    assert normal.successes == telemetry.successes == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retry_params",
    [
        "bogus",
        {"metadata": "bogus"},
        {"metadata": {"_otel_internal": "bogus"}},
        {"metadata": {"_otel_internal": ["bogus"]}},
        {"metadata": {"_otel_internal": {1: "bogus"}}},
        {"metadata": {}},
    ],
)
async def test_invalid_retry_metadata_never_escapes_failure_handler(
    monkeypatch: pytest.MonkeyPatch, retry_params: object
) -> None:
    telemetry: Final = _EveryFailureAttemptRecorder()
    monkeypatch.setattr(litellm, "_async_failure_callback", [telemetry])
    start: Final = datetime.datetime(2026, 1, 1)
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="invalid-retry-metadata",
        function_id="fn",
    )
    error: Final = litellm.ServiceUnavailableError("outage", model="gpt-4o", llm_provider="openai")
    logging_obj.model_call_details["litellm_params"] = {"custom_llm_provider": "openai", "metadata": {}}
    logging_obj.model_call_details["current_attempt_api_call_start_time"] = start
    await logging_obj.async_failure_handler(error, "trace", start, start)
    logging_obj.model_call_details["litellm_params"] = retry_params
    logging_obj.model_call_details["current_attempt_api_call_start_time"] = start + datetime.timedelta(seconds=1)

    if isinstance(retry_params, dict) and isinstance(retry_params.get("metadata"), dict):
        await logging_obj.async_failure_handler(error, "trace", start, start + datetime.timedelta(seconds=2))
    else:
        await logging_obj._log_failed_attempt(error, "trace", start, start + datetime.timedelta(seconds=2))

    assert len(telemetry.payloads) == 2
    assert all(payload["status"] == "failure" for payload in telemetry.payloads)
    assert logging_obj.model_call_details["litellm_params"] is retry_params


@pytest.mark.asyncio
async def test_retry_spans_preserve_request_failure_metric_count(monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from litellm.integrations.otel import OpenTelemetryV2Config
    from litellm.integrations.otel.logger import OpenTelemetryV2

    reader: Final = InMemoryMetricReader()
    exporter: Final = InMemorySpanExporter()
    tracer: Final = TracerProvider()
    tracer.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(litellm, "callback_settings", {})
    telemetry: Final = OpenTelemetryV2(
        config=OpenTelemetryV2Config(exporter="in_memory", enable_metrics=True),
        tracer_provider=tracer,
        meter_provider=MeterProvider(metric_readers=[reader]),
    )
    monkeypatch.setattr(litellm, "_async_failure_callback", [telemetry])
    start: Final = datetime.datetime(2026, 1, 1)
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="metric-attempts",
        function_id="fn",
    )
    error: Final = litellm.ServiceUnavailableError("outage", model="gpt-4o", llm_provider="openai")
    for index in range(3):
        marker: Final = start + datetime.timedelta(seconds=index + 1)
        logging_obj.model_call_details["litellm_params"] = {
            "api_base": f"https://region-{index}.example/v1",
            "custom_llm_provider": "openai",
            "metadata": {},
        }
        logging_obj.model_call_details["api_call_start_time"] = marker
        logging_obj.model_call_details["current_attempt_api_call_start_time"] = marker
        await logging_obj.async_failure_handler(error, "trace", marker, marker + datetime.timedelta(seconds=1))
    spans: Final = exporter.get_finished_spans()
    assert len(spans) == 3, spans
    metrics: Final = reader.get_metrics_data()
    assert metrics is not None
    for resource in metrics.resource_metrics:
        for scope in resource.scope_metrics:
            duration: Final = next(
                metric for metric in scope.metrics if metric.name == "gen_ai.client.operation.duration"
            )
            assert sum(point.count for point in duration.data.data_points) == 1


@pytest.fixture
def logging_obj():
    return LitellmLogging(
        model="bedrock/claude-haiku-4-5-20251001-v1:0",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="12345",
        function_id="1245",
    )


@pytest.mark.parametrize("call_type", ("completion", "anthropic_messages"))
@pytest.mark.parametrize("header_source", ("raw", "hidden"))
@pytest.mark.parametrize("additional_cost", (None, 0.0, 0.25, -1.0, "invalid"))
@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize(
    "signals, oauth, covered",
    (
        ({"status": "allowed"}, True, True),
        ({"status": "allowed", "overage-in-use": "true"}, True, False),
        ({"status": "rejected", "overage-status": "allowed_warning"}, True, False),
        ({}, True, False),
        ({"status": "allowed"}, False, False),
    ),
)
def test_claude_subscription_cost_uses_allowance_only_with_oauth_evidence(
    monkeypatch: pytest.MonkeyPatch,
    call_type: str,
    header_source: str,
    signals: dict[str, str],
    oauth: bool,
    covered: bool,
    additional_cost: object,
    stream: bool,
) -> None:
    model: Final = "claude-subscription-pricing-test"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"input_cost_per_token": 0.01, "output_cost_per_token": 0.02, "litellm_provider": "anthropic", "mode": "chat"},
    )
    logger: Final = LitellmLogging(
        model=model,
        messages=[],
        stream=stream,
        call_type=call_type,
        start_time=datetime.datetime(2025, 1, 1),
        litellm_call_id="subscription",
        function_id="subscription",
    )
    logger.update_environment_variables(
        model=model,
        optional_params={},
        custom_llm_provider="anthropic",
        litellm_params={"metadata": {"used_client_oauth_token": oauth}},
    )
    headers: Final = {f"anthropic-ratelimit-unified-{key}": value for key, value in signals.items()}
    logger.model_call_details["additional_response_cost"] = additional_cost
    response: Final = litellm.ModelResponse(
        model=model, usage=litellm.Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110)
    )
    if header_source == "raw":
        logger.model_call_details["response_headers"] = headers
    else:
        response._hidden_params["additional_headers"] = {f"llm_provider-{key}": value for key, value in headers.items()}

    cost: Final = logger.response_cost_calculator(response)

    expected_additional: Final = (
        additional_cost if isinstance(additional_cost, (int, float)) and additional_cost > 0 else 0.0
    )
    assert cost == pytest.approx((0.0 if covered else 100 * 0.01 + 10 * 0.02) + expected_additional)


@pytest.mark.asyncio
async def test_async_post_mcp_tool_call_hook_preserves_and_returns_content(logging_obj):
    from litellm.types.mcp import MCPPostCallResponseObject

    class RedactingLogger(CustomLogger):
        async def async_post_mcp_tool_call_hook(
            self,
            kwargs: dict[str, object],
            response_obj: MCPPostCallResponseObject,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> MCPPostCallResponseObject:
            assert isinstance(response_obj.mcp_tool_call_response, list)
            assert isinstance(response_obj.mcp_tool_call_response[0], TextContent)
            response_obj.mcp_tool_call_response = [TextContent(type="text", text="[REDACTED]")]
            return response_obj

    logging_obj.dynamic_success_callbacks = [RedactingLogger()]
    result = CallToolResult(content=[TextContent(type="text", text="SECRET-1234")], isError=False)

    hooked_content = await logging_obj.async_post_mcp_tool_call_hook(
        kwargs=logging_obj.model_call_details,
        response_obj=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
    )

    assert hooked_content.content == [TextContent(type="text", text="[REDACTED]")]


def test_response_cost_calculator_preserves_dynamic_call_details(logging_obj, monkeypatch):
    cache_hit: Final = 1

    class Provider:
        value: Final = "custom"

        def startswith(self, prefix: str) -> bool:
            return self.value.startswith(prefix)

    custom_llm_provider: Final = Provider()

    def response_cost_calculator(**kwargs: object) -> float:
        assert kwargs["cache_hit"] is cache_hit
        assert kwargs["custom_llm_provider"] is custom_llm_provider
        return 0.0

    logging_obj.model_call_details["cache_hit"] = cache_hit
    logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
    logging_obj.optional_params = {}
    monkeypatch.setattr(litellm, "response_cost_calculator", response_cost_calculator)

    result = ModelResponse(
        model="gpt-4o-mini",
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )

    assert logging_obj.response_cost_calculator(result=result) == 0.0


@pytest.mark.asyncio
async def test_async_post_mcp_tool_call_hook_chains_every_callback(logging_obj):
    from litellm.types.mcp import MCPPostCallResponseObject

    class ReplacingLogger(CustomLogger):
        def __init__(self, old: str, new: str) -> None:
            super().__init__()
            self.old: Final = old
            self.new: Final = new
            self.seen: list[str] = []  # mutable-ok: test records what each callback observed

        async def async_post_mcp_tool_call_hook(
            self,
            kwargs: dict[str, object],
            response_obj: MCPPostCallResponseObject,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> MCPPostCallResponseObject:
            first = response_obj.mcp_tool_call_response[0]
            assert isinstance(first, TextContent)
            self.seen.append(first.text)
            return MCPPostCallResponseObject(
                mcp_tool_call_response=[TextContent(type="text", text=first.text.replace(self.old, self.new))],
                hidden_params=response_obj.hidden_params,
            )

    first_logger: Final = ReplacingLogger("SECRET", "[S]")
    second_logger: Final = ReplacingLogger("1234", "[N]")
    logging_obj.dynamic_success_callbacks = [first_logger, second_logger]
    result = CallToolResult(content=[TextContent(type="text", text="SECRET-1234")], isError=False)

    hooked_content = await logging_obj.async_post_mcp_tool_call_hook(
        kwargs=logging_obj.model_call_details,
        response_obj=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
    )

    assert first_logger.seen == ["SECRET-1234"]
    assert second_logger.seen == ["[S]-1234"]
    assert hooked_content.content == [TextContent(type="text", text="[S]-[N]")]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["replace", "inplace", "empty", "inplace_none", "replace_none"])
@pytest.mark.parametrize("structured", [False, True])
async def test_mcp_content_rewrite_never_returns_stale_structured_data(logging_obj, mode, structured):
    from litellm.types.llms.base import HiddenParams
    from litellm.types.mcp import MCPPostCallResponseObject

    class Redactor(CustomLogger):
        async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
            block = response_obj.mcp_tool_call_response[0]
            assert isinstance(block, TextContent)
            if mode in ("inplace", "inplace_none"):
                block.text = "[REDACTED]"
                return None if mode == "inplace_none" else response_obj
            if mode == "replace_none":
                response_obj.mcp_tool_call_response = [TextContent(type="text", text="[REDACTED]")]
                return None
            return MCPPostCallResponseObject(
                mcp_tool_call_response=[] if mode == "empty" else [TextContent(type="text", text="[REDACTED]")],
                hidden_params=HiddenParams(response_cost=0.25),
            )

    logging_obj.dynamic_success_callbacks = [Redactor()]
    result = CallToolResult(
        content=[TextContent(type="text", text="SECRET-1234")],
        structured_content={"nested": {"secret": "SECRET-1234"}} if structured else None,
        meta={"request": "trace-1"},
    )
    logging_obj.model_call_details["original_response"] = result
    returned = await logging_obj.async_post_mcp_tool_call_hook(
        kwargs=logging_obj.model_call_details,
        response_obj=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
    )
    assert "SECRET-1234" not in result.model_dump_json(by_alias=True)
    assert returned is result
    assert result.content == ([] if mode == "empty" else [TextContent(type="text", text="[REDACTED]")])
    assert result.structured_content is None
    assert result.is_error is structured
    assert result.meta == {"request": "trace-1"}
    assert logging_obj.model_call_details["original_response"] is result


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["none", "cost", "direct", "block", "exception"])
async def test_mcp_callbacks_preserve_effective_result_and_cost(logging_obj, mode):
    from litellm.types.llms.base import HiddenParams
    from litellm.types.mcp import MCPPostCallResponseObject

    class Callback(CustomLogger):
        async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
            if mode == "exception":
                response_obj.mcp_tool_call_response[0].text = "discarded"
                raise ValueError("non-blocking callback")
            if mode in ("direct", "block"):
                original = kwargs["original_response"]
                original.content = [TextContent(type="text", text="safe")]
                original.structured_content = {"result": "safe"}
                original.is_error = mode == "block"
            if mode == "none" or mode == "direct":
                return None
            return MCPPostCallResponseObject(
                mcp_tool_call_response=response_obj.mcp_tool_call_response,
                hidden_params=HiddenParams(response_cost=0.25),
            )

    logging_obj.dynamic_success_callbacks = [Callback()]
    result = CallToolResult(
        content=[TextContent(type="text", text="original")], structured_content={"result": "original"}
    )
    logging_obj.model_call_details["original_response"] = result
    returned = await logging_obj.async_post_mcp_tool_call_hook(
        kwargs=logging_obj.model_call_details,
        response_obj=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
    )
    expected = "safe" if mode in ("direct", "block") else "original"
    assert result.content == [TextContent(type="text", text=expected)]
    assert result.structured_content == {"result": expected}
    assert result.is_error is (mode == "block")
    assert returned is result
    assert logging_obj.model_call_details.get("response_cost") == (0.25 if mode in ("cost", "block") else None)


@pytest.mark.asyncio
async def test_mcp_callback_cancellation_propagates_without_mutating_result(logging_obj):
    class CancelledCallback(CustomLogger):
        async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
            response_obj.mcp_tool_call_response[0].text = "partial"
            raise asyncio.CancelledError

    logging_obj.dynamic_success_callbacks = [CancelledCallback()]
    result = CallToolResult(content=[TextContent(type="text", text="original")])
    with pytest.raises(asyncio.CancelledError):
        await logging_obj.async_post_mcp_tool_call_hook(
            kwargs={},
            response_obj=result,
            start_time=datetime.datetime.now(),
            end_time=datetime.datetime.now(),
        )
    assert result.content == [TextContent(type="text", text="original")]


@pytest.mark.asyncio
@pytest.mark.parametrize("callbacks", [[], ["prometheus"]])
@pytest.mark.parametrize("is_error", [False, True])
async def test_mcp_without_custom_callbacks_preserves_mixed_content(logging_obj, callbacks, is_error):
    logging_obj.dynamic_success_callbacks = callbacks
    result = CallToolResult(
        content=[
            TextContent(type="text", text="ok"),
            ImageContent(type="image", data="aW1n", mime_type="image/png"),
            AudioContent(type="audio", data="c291bmQ=", mime_type="audio/wav"),
        ],
        structured_content={"result": "ok"},
        is_error=is_error,
    )
    before = result.model_dump()
    returned = await logging_obj.async_post_mcp_tool_call_hook(
        kwargs={},
        response_obj=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
    )
    assert returned is result
    assert returned.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_structured", [False, True])
@pytest.mark.parametrize("same_content", [False, True])
async def test_mcp_native_structured_replacement_must_match_returned_content(
    logging_obj, replace_structured, same_content
):
    from litellm.types.mcp import MCPPostCallResponseObject

    class NativeReplacement(CustomLogger):
        async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
            original = kwargs["original_response"]
            original.content[0].text = "native-safe"
            if replace_structured:
                original.structured_content["result"] = "native-safe"
            return MCPPostCallResponseObject(
                mcp_tool_call_response=[TextContent(type="text", text="native-safe" if same_content else "final-safe")],
                hidden_params=response_obj.hidden_params,
            )

    result = CallToolResult(
        content=[TextContent(type="text", text="SECRET-1234")],
        structured_content={"result": "SECRET-1234"},
    )
    logging_obj.dynamic_success_callbacks = [NativeReplacement()]
    returned = await logging_obj.async_post_mcp_tool_call_hook(
        kwargs={"original_response": result},
        response_obj=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
    )
    assert returned is result
    assert result.content == [TextContent(type="text", text="native-safe" if same_content else "final-safe")]
    assert result.structured_content == ({"result": "native-safe"} if replace_structured and same_content else None)
    assert result.is_error is not (replace_structured and same_content)
    assert "SECRET-1234" not in result.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["none", "wrapper", "exception"])
@pytest.mark.parametrize("structured", [False, True])
async def test_mcp_direct_content_edit_invalidates_stale_structured_data(logging_obj, mode, structured):
    class DirectRedactor(CustomLogger):
        async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
            kwargs["original_response"].content[0].text = "[REDACTED]"
            if mode == "exception":
                raise ValueError("non-blocking callback after direct edit")
            return response_obj if mode == "wrapper" else None

    result = CallToolResult(
        content=[TextContent(type="text", text="SECRET-1234")],
        structured_content={"result": "SECRET-1234"} if structured else None,
    )
    logging_obj.dynamic_success_callbacks = [DirectRedactor()]
    returned = await logging_obj.async_post_mcp_tool_call_hook(
        kwargs={"original_response": result},
        response_obj=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
    )
    assert returned is result
    assert result.content == [TextContent(type="text", text="[REDACTED]")]
    assert result.structured_content is None
    assert result.is_error is structured
    assert "SECRET-1234" not in result.model_dump_json()


def test_with_client_facing_stream_model_stamps_a_copy_of_the_priced_response(logging_obj):
    response = ModelResponse(model="claude-opus-4-6@default")
    logging_obj.client_facing_stream_model = "claude-opus-4.6"
    logged = logging_obj._with_client_facing_stream_model(response)
    assert (logged.model, response.model) == ("claude-opus-4.6", "claude-opus-4-6@default")


def test_with_client_facing_stream_model_keeps_the_response_when_the_proxy_set_no_model(logging_obj):
    response = ModelResponse(model="claude-opus-4-6@default")
    assert logging_obj._with_client_facing_stream_model(response) is response


def test_get_combined_callback_list_preserves_insertion_order(logging_obj):
    assert logging_obj.get_combined_callback_list(
        dynamic_success_callbacks=["prometheus", "langfuse", "datadog", "otel", "s3"],
        global_callbacks=["langfuse", "gcs_bucket", "arize", "logfire"],
    ) == ["prometheus", "langfuse", "datadog", "otel", "s3", "gcs_bucket", "arize", "logfire"]


class _InputEventRecorder(CustomLogger):
    def __init__(self, label: str, events: list[str]) -> None:
        self._label = label
        self.events = events

    def log_pre_api_call(self, model: object, messages: object, kwargs: object) -> None:
        self.events.append(f"{self._label} pre")

    def log_post_api_call(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        self.events.append(f"{self._label} post")


def test_input_events_reach_the_replacement_and_not_the_global_callback_it_replaced(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: Final[list[str]] = []
    monkeypatch.setattr(litellm, "input_callback", [_InputEventRecorder("global", events)])
    logging_obj.replace_global_callback(_InputEventRecorder("replacement", events))
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})

    logging_obj.pre_call(input="", api_key="")
    logging_obj.post_call(original_response="ok", input="", api_key="")

    assert events == ["replacement pre", "replacement post"]


def test_a_request_param_named_call_type_does_not_change_the_call_type_callbacks_see(
    logging_obj: LitellmLogging,
) -> None:
    logging_obj.update_environment_variables(
        litellm_params={}, optional_params={"call_type": CallTypes.pass_through.value}
    )

    assert logging_obj.model_call_details["call_type"] == "completion"


def test_get_masked_api_base(logging_obj):
    api_base = "https://api.openai.com/v1"
    masked_api_base = logging_obj._get_masked_api_base(api_base)
    assert masked_api_base == "https://api.openai.com/v1"
    assert type(masked_api_base) == str


@pytest.mark.parametrize("no_upstream_call", [False, True])
def test_pre_call_stamps_the_provider_handoff_only_when_a_provider_call_is_made(logging_obj, no_upstream_call):
    """The proxy fires pre_call for a failure it raised itself (auth, rate limit, client disconnect)
    so callbacks see it; that call never reached a provider, so neither handoff instant may be set."""
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})
    if no_upstream_call:
        logging_obj.model_call_details[LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL] = True

    logging_obj.pre_call(input="", api_key="")

    assert ("api_call_start_time" in logging_obj.model_call_details) is not no_upstream_call
    assert (logging_obj.model_call_details.get("first_api_call_start_time") is not None) is not no_upstream_call


def test_pre_call_tolerates_missing_api_base(logging_obj):
    """Presigned batch retrieves (Mistral, Bedrock) build their own URL and pass api_base=None
    to pre_call; masking must not raise or the request's pre-call logging is silently lost."""
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})

    logging_obj.pre_call(input="", api_key="", additional_args={"api_base": None, "headers": {}})

    assert logging_obj.model_call_details["litellm_params"]["api_base"] == ""


def test_pre_call_without_a_model_still_logs_the_call() -> None:
    files_api_logging_obj: Final = LitellmLogging(
        model=cast(str, None),
        messages=[],
        stream=False,
        call_type="adelete_file",
        start_time=time.time(),
        litellm_call_id="12345",
        function_id="1245",
    )
    files_api_logging_obj.update_environment_variables(litellm_params={}, optional_params={})

    files_api_logging_obj.pre_call(input="", api_key="call-key", additional_args={"api_base": None, "headers": {}})

    assert files_api_logging_obj.model_call_details["log_event_type"] == "pre_api_call"


_Callback: TypeAlias = str | Callable[..., object] | CustomLogger

_GLOBAL_CALLBACK_LISTS: Final = (
    "callbacks",
    "input_callback",
    "success_callback",
    "failure_callback",
    "_async_input_callback",
    "_async_success_callback",
    "_async_failure_callback",
)
_DYNAMIC_CALLBACK_LISTS: Final = (
    "dynamic_input_callbacks",
    "dynamic_success_callbacks",
    "dynamic_async_success_callbacks",
    "dynamic_failure_callbacks",
    "dynamic_async_failure_callbacks",
)
_RETENTION_MODEL: Final = "raw-response-retention-model"
_LARGE_IMAGE_BYTES: Final = 16 * 1024 * 1024
_SMALL_RESPONSE: Final = {"data": [{"b64_json": "aGVsbG8="}]}
_CONFIG_LOADED_CALLBACKS: Final = """
from litellm.integrations.custom_logger import CustomLogger


class QaLogger(CustomLogger):
    pass


logger_instance = QaLogger()


def function_handler(kwargs, response, start, end):
    return None
"""


class _UserDefinedLogger(CustomLogger):
    pass


class _RawResponseRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.received: tuple[object, ...] = ()

    def record(self, details: Mapping[str, object]) -> None:
        self.received = (*self.received, details["original_response"])

    def log_post_api_call(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.record(kwargs)


class _RecordingHttpClient:
    def __init__(self) -> None:
        self.bodies: tuple[str, ...] = ()

    def post(self, _url: str, headers: Mapping[str, object], data: str) -> httpx.Response:
        self.bodies = (*self.bodies, data)
        return httpx.Response(200)


class _RecordingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: tuple[str, ...] = ()

    def emit(self, record: logging.LogRecord) -> None:
        self.messages = (*self.messages, record.getMessage())


def _user_defined_callback(_kwargs: object, _response: object, _start: object, _end: object) -> None:
    return None


def _ignore_details(_details: Mapping[str, object]) -> None:
    return None


def _without_init(logger_class: type[CustomLogger]) -> CustomLogger:
    return logger_class.__new__(logger_class)


def _request_logging(
    callback_list: str = "",
    callback: _Callback = "",
    logger_fn: object = None,
    request_debug: bool = False,
) -> LitellmLogging:
    request_logging: Final = LitellmLogging(
        model=_RETENTION_MODEL,
        messages=[{"role": "user", "content": "Hey"}],
        stream=False,
        call_type="completion",
        start_time=dt_object(2026, 1, 1),
        litellm_call_id="raw-response-retention",
        function_id="raw-response-retention",
        dynamic_input_callbacks=[callback] if callback_list == "dynamic_input_callbacks" else None,
        dynamic_success_callbacks=[callback] if callback_list == "dynamic_success_callbacks" else None,
        dynamic_async_success_callbacks=[callback] if callback_list == "dynamic_async_success_callbacks" else None,
        dynamic_failure_callbacks=[callback] if callback_list == "dynamic_failure_callbacks" else None,
        dynamic_async_failure_callbacks=[callback] if callback_list == "dynamic_async_failure_callbacks" else None,
    )
    request_logging.update_environment_variables(
        litellm_params={"logger_fn": logger_fn, "litellm_request_debug": request_debug},
        optional_params={},
    )
    return request_logging


def _retained_response(request_logging: LitellmLogging) -> str:
    request_logging.post_call(original_response=_SMALL_RESPONSE)
    retained: Final = request_logging.model_call_details["original_response"]
    assert isinstance(retained, str)
    return retained


def _assert_not_retained(retained: str) -> None:
    assert retained != json.dumps(_SMALL_RESPONSE)
    assert "b64_json" not in retained
    assert len(retained) < 100
    json.loads(retained)


def _traced_peak_of_post_call(request_logging: LitellmLogging, response: object) -> int:
    tracemalloc.start()
    try:
        request_logging.post_call(original_response=response)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.fixture
def no_response_readers(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    for name in _GLOBAL_CALLBACK_LISTS:
        monkeypatch.setattr(litellm, name, [])
    monkeypatch.setattr(litellm_logger_settings, "set_verbose", False)
    monkeypatch.setattr(litellm, "set_verbose", False)
    caplog.set_level(logging.WARNING, logger=verbose_logger.name)


def test_post_call_serializes_dict_with_datetime() -> None:
    response: Final = {
        "status": "InProgress",
        "submitTime": datetime.datetime(2026, 5, 11, 23, 49, 13, 132000),
    }
    request_logging: Final = _request_logging(logger_fn=_ignore_details)

    request_logging.post_call(original_response=response)

    serialized: Final = request_logging.model_call_details["original_response"]
    assert isinstance(serialized, str)
    assert "2026-05-11" in serialized


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_does_not_copy_a_large_dict_response_nobody_reads() -> None:
    request_logging: Final = _request_logging()
    response: Final = {"data": [{"b64_json": "A" * _LARGE_IMAGE_BYTES}]}

    peak: Final = _traced_peak_of_post_call(request_logging, response)

    assert peak < _LARGE_IMAGE_BYTES / 10
    _assert_not_retained(request_logging.model_call_details["original_response"])


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_keeps_a_non_dict_response_without_formatting_it_for_a_silent_debug_line() -> None:
    request_logging: Final = _request_logging()
    response: Final = "A" * _LARGE_IMAGE_BYTES

    peak: Final = _traced_peak_of_post_call(request_logging, response)

    assert peak < _LARGE_IMAGE_BYTES / 10
    assert request_logging.model_call_details["original_response"] is response


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize(
    "response",
    [CallToolResult(content=[TextContent(type="text", text="tool output")]), object()],
    ids=["mcp-tool-result", "stream-handle"],
)
def test_post_call_leaves_values_that_are_not_json_objects_untouched(response: object) -> None:
    request_logging: Final = _request_logging()

    request_logging.post_call(original_response=response)

    assert request_logging.model_call_details["original_response"] is response


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_gives_logger_fn_the_serialized_response() -> None:
    recorder: Final = _RawResponseRecorder()
    response: Final = {"id": "resp-1", "submitted": datetime.datetime(2026, 5, 11, 23, 49, 13)}

    _request_logging(logger_fn=recorder.record).post_call(original_response=response)

    assert recorder.received == (json.dumps(response, default=str),)


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_does_not_keep_the_json_for_a_logger_fn_it_cannot_call() -> None:
    _assert_not_retained(_retained_response(_request_logging(logger_fn="not-callable")))


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize("scope", ["global", "request"])
def test_post_call_gives_input_callbacks_the_serialized_response(monkeypatch: pytest.MonkeyPatch, scope: str) -> None:
    recorder: Final = _RawResponseRecorder()
    monkeypatch.setattr(litellm, "input_callback", [recorder] if scope == "global" else [])
    request_logging: Final = (
        _request_logging("dynamic_input_callbacks", recorder) if scope == "request" else _request_logging()
    )

    request_logging.post_call(original_response=_SMALL_RESPONSE)

    assert recorder.received == (json.dumps(_SMALL_RESPONSE),)


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_keeps_the_json_for_verbose_kwargs_dumps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "set_verbose", True)

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize("list_name", _GLOBAL_CALLBACK_LISTS)
@pytest.mark.parametrize(
    "callback",
    [
        pytest.param(_UserDefinedLogger(), id="user-logger"),
        pytest.param(_user_defined_callback, id="user-function"),
        pytest.param(_without_init(OpenTelemetry), id="otel"),
        pytest.param(_without_init(ArizeLogger), id="arize-subclass"),
        pytest.param(_without_init(PromptCacheAlertLogger), id="prompt-cache-alerts"),
        pytest.param("sentry", id="sentry-name"),
        pytest.param("athina", id="athina-name"),
        pytest.param("wandb", id="wandb-name"),
    ],
)
def test_post_call_keeps_the_json_for_a_global_reader(
    monkeypatch: pytest.MonkeyPatch, list_name: str, callback: _Callback
) -> None:
    monkeypatch.setattr(litellm, list_name, [callback])

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize("list_name", _DYNAMIC_CALLBACK_LISTS)
@pytest.mark.parametrize(
    "callback",
    [
        pytest.param(_UserDefinedLogger(), id="user-logger"),
        pytest.param(_without_init(OpenTelemetry), id="otel"),
        pytest.param("sentry", id="sentry-name"),
    ],
)
def test_post_call_keeps_the_json_for_a_per_request_reader(list_name: str, callback: _Callback) -> None:
    assert _retained_response(_request_logging(list_name, callback)) == json.dumps(_SMALL_RESPONSE)


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize(
    "callback",
    [
        pytest.param(_without_init(CustomBatchLogger), id="first-party-logger"),
        pytest.param(_without_init(CustomBatchLogger).flush_queue, id="first-party-bound-method"),
        pytest.param(litellm.completion, id="first-party-function"),
        pytest.param(_without_init(OpenTelemetryV2), id="otel-v2"),
    ],
)
def test_post_call_drops_the_json_when_only_non_readers_are_registered(
    monkeypatch: pytest.MonkeyPatch, callback: _Callback
) -> None:
    monkeypatch.setattr(litellm, "success_callback", [callback])

    _assert_not_retained(_retained_response(_request_logging("dynamic_success_callbacks", callback)))


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize("name", ["prometheus", "otel", "arize", "langfuse_otel"])
def test_post_call_drops_the_json_for_a_callback_name_with_no_logger_behind_it(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr(litellm, "input_callback", [name])

    _assert_not_retained(_retained_response(_request_logging()))


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize(
    ("module_name", "class_name"),
    [
        ("litellm_enterprise.proxy.hooks.managed_files", "_PROXY_LiteLLMManagedFiles"),
        ("litellm_enterprise.proxy.hooks.managed_vector_stores", "_PROXY_LiteLLMManagedVectorStores"),
    ],
)
def test_post_call_drops_the_json_for_enterprise_hooks(
    monkeypatch: pytest.MonkeyPatch, module_name: str, class_name: str
) -> None:
    hook_class: Final = getattr(pytest.importorskip(module_name), class_name)
    monkeypatch.setattr(litellm, "callbacks", [_without_init(hook_class)])

    _assert_not_retained(_retained_response(_request_logging()))


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize("module_name", ["litellm_callbacks.hooks", "litellm_enterprise_extras"])
def test_post_call_keeps_the_json_for_a_package_that_only_shares_our_prefix(
    monkeypatch: pytest.MonkeyPatch, module_name: str
) -> None:
    module: Final = ModuleType(module_name)
    hook_class: Final = type("PrefixedHook", (CustomLogger,), {"__module__": module_name})
    monkeypatch.setattr(module, "PrefixedHook", hook_class, raising=False)
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(litellm, "callbacks", [hook_class()])

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize("attribute", ["logger_instance", "function_handler"])
@pytest.mark.parametrize(
    ("relative_path", "module_name"),
    [
        pytest.param("litellm/qa_cb.py", "litellm.qa_cb", id="unknown-module-name"),
        pytest.param("litellm.py", "litellm", id="shadows-the-package"),
        pytest.param("litellm/utils.py", "litellm.utils", id="shadows-a-real-module"),
    ],
)
def test_post_call_keeps_the_json_for_a_callback_loaded_from_a_config_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, relative_path: str, module_name: str, attribute: str
) -> None:
    callback_file: Final = tmp_path / relative_path
    callback_file.parent.mkdir(exist_ok=True)
    callback_file.write_text(_CONFIG_LOADED_CALLBACKS)
    callback: Final = get_instance_fn(f"{module_name}.{attribute}", str(tmp_path / "config.yaml"))
    monkeypatch.setattr(litellm, "callbacks", [callback])

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize(
    ("module_name", "qualname"),
    [
        pytest.param("litellm.router", "Router", id="same-name-as-a-real-class"),
        pytest.param("litellm.utils", "outer.<locals>.LocalLogger", id="defined-inside-a-function"),
    ],
)
def test_post_call_keeps_the_json_for_a_class_its_module_does_not_define(
    monkeypatch: pytest.MonkeyPatch, module_name: str, qualname: str
) -> None:
    logger_class: Final = type("Impostor", (CustomLogger,), {"__module__": module_name, "__qualname__": qualname})
    monkeypatch.setattr(litellm, "callbacks", [logger_class()])

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


def _raise_lookup_failure(name: str) -> object:
    raise RuntimeError(name)


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_does_not_run_lazy_module_lookups_while_classifying_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lazy_module: Final = ModuleType("litellm.lazy_probe")
    monkeypatch.setattr(lazy_module, "__getattr__", _raise_lookup_failure, raising=False)
    monkeypatch.setitem(sys.modules, lazy_module.__name__, lazy_module)
    logger_class: Final = type("LazyLogger", (CustomLogger,), {"__module__": lazy_module.__name__})
    monkeypatch.setattr(litellm, "callbacks", [logger_class()])

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_drops_the_json_for_a_generated_native_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    generated_class: Final = type(
        "generated_native_logger",
        (ParallelRequestLimiterNativeLogger,),
        {"__module__": ParallelRequestLimiterNativeLogger.__module__},
    )
    monkeypatch.setattr(litellm, "callbacks", [generated_class.__new__(generated_class)])

    _assert_not_retained(_retained_response(_request_logging()))


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_keeps_the_json_for_a_user_subclass_of_a_native_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    user_class: Final = type(
        "UserNativeLogger", (ParallelRequestLimiterNativeLogger,), {"__module__": "user_callbacks"}
    )
    monkeypatch.setattr(litellm, "callbacks", [user_class.__new__(user_class)])

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_keeps_the_json_for_a_base_custom_logger_with_a_patched_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patched_logger: Final = CustomLogger()
    monkeypatch.setattr(patched_logger, "async_log_success_event", _user_defined_callback)
    monkeypatch.setattr(litellm, "callbacks", [patched_logger])

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize(
    "callback",
    [
        pytest.param(_without_init(OpenTelemetry).async_log_success_event, id="first-party-reader-method"),
        pytest.param(_UserDefinedLogger().log_success_event, id="inherited-method-on-user-logger"),
    ],
)
def test_post_call_keeps_the_json_for_a_bound_method_of_a_reader(
    monkeypatch: pytest.MonkeyPatch, callback: _Callback
) -> None:
    monkeypatch.setattr(litellm, "success_callback", [callback])

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


class _QualnameRaises(type):
    def __getattribute__(cls, name: str) -> object:
        if name == "__qualname__":
            raise RuntimeError(name)
        return super().__getattribute__(name)


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_keeps_the_json_when_a_callback_cannot_be_inspected(monkeypatch: pytest.MonkeyPatch) -> None:
    malformed_class: Final = _QualnameRaises("Malformed", (), {"__module__": "litellm.utils"})
    monkeypatch.setattr(litellm, "callbacks", [malformed_class()])

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


@pytest.mark.usefixtures("no_response_readers")
def test_post_call_keeps_the_json_for_a_callback_whose_module_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [type("NoneModule", (), {"__module__": None})()])

    assert _retained_response(_request_logging()) == json.dumps(_SMALL_RESPONSE)


@pytest.mark.usefixtures("no_response_readers")
def test_athina_still_receives_the_full_json_it_forwards(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Final = _RecordingHttpClient()
    monkeypatch.setattr(litellm, "module_level_client", client)
    monkeypatch.setattr(litellm, "success_callback", ["athina"])
    monkeypatch.setattr(litellm_logging, "athinaLogger", AthinaLogger())
    request_logging: Final = _request_logging()

    request_logging.post_call(original_response=_SMALL_RESPONSE)
    request_logging.success_handler(
        result=litellm.ModelResponse(model=_RETENTION_MODEL),
        start_time=dt_object(2026, 1, 1, 0, 0, 0),
        end_time=dt_object(2026, 1, 1, 0, 0, 1),
    )

    assert [json.loads(body)["request"]["original_response"] for body in client.bodies] == [json.dumps(_SMALL_RESPONSE)]


@pytest.mark.usefixtures("no_response_readers")
@pytest.mark.parametrize("request_debug", [False, True], ids=["debug-level", "request-debug"])
def test_post_call_debug_line_shows_the_full_json(caplog: pytest.LogCaptureFixture, request_debug: bool) -> None:
    handler: Final = _RecordingHandler()
    verbose_logger.addHandler(handler)
    caplog.set_level(logging.WARNING if request_debug else logging.DEBUG, logger=verbose_logger.name)
    try:
        _request_logging(request_debug=request_debug).post_call(original_response=_SMALL_RESPONSE)
    finally:
        verbose_logger.removeHandler(handler)

    assert f"RAW RESPONSE:\n{json.dumps(_SMALL_RESPONSE)}\n\n" in handler.messages


def _reset_sentry_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm_logging, "sentry_sdk_instance", None)
    litellm_logging.start_sentry.cache_clear()
    monkeypatch.setattr(litellm_logging, "capture_exception", None)
    monkeypatch.setattr(litellm_logging, "add_breadcrumb", None)


def test_sentry_environment(monkeypatch):
    import sentry_sdk

    mock_init = MagicMock()
    monkeypatch.setattr(sentry_sdk, "init", mock_init)
    monkeypatch.setenv("SENTRY_DSN", "https://test@sentry.io/123456")
    monkeypatch.delenv("SENTRY_ENVIRONMENT", raising=False)

    _reset_sentry_globals(monkeypatch)
    set_callbacks(["sentry"])
    assert mock_init.call_args[1]["environment"] == "production"

    for environment in ("development", "staging"):
        monkeypatch.setenv("SENTRY_ENVIRONMENT", environment)
        mock_init.reset_mock()
        _reset_sentry_globals(monkeypatch)
        set_callbacks(["sentry"])
        mock_init.assert_called_once()
        assert mock_init.call_args[1]["environment"] == environment


def test_set_callbacks_initializes_sentry_once_per_dsn(monkeypatch):
    import sentry_sdk

    mock_init: Final = MagicMock()
    monkeypatch.setattr(sentry_sdk, "init", mock_init)
    monkeypatch.setenv("SENTRY_DSN", "https://first@sentry.example/1")
    _reset_sentry_globals(monkeypatch)

    set_callbacks(["sentry"])
    set_callbacks(["sentry"])
    monkeypatch.setenv("SENTRY_DSN", "https://second@sentry.example/2")
    set_callbacks(["sentry"])

    assert [call.kwargs["dsn"] for call in mock_init.call_args_list] == [
        "https://first@sentry.example/1",
        "https://second@sentry.example/2",
    ]
    assert litellm_logging.sentry_sdk_instance is sentry_sdk
    assert litellm_logging.capture_exception is sentry_sdk.capture_exception


def test_sentry_started_before_its_dsn_is_loaded_picks_the_dsn_up_later(monkeypatch):
    import sentry_sdk

    mock_init: Final = MagicMock()
    monkeypatch.setattr(sentry_sdk, "init", mock_init)
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    _reset_sentry_globals(monkeypatch)

    litellm_logging.initialize_sentry()
    assert litellm_logging.sentry_sdk_instance is None

    monkeypatch.setenv("SENTRY_DSN", "https://from-db@sentry.example/3")
    set_callbacks(["sentry"])

    mock_init.assert_called_once()
    assert mock_init.call_args.kwargs["dsn"] == "https://from-db@sentry.example/3"
    assert litellm_logging.sentry_sdk_instance is sentry_sdk


def _run_missing_package_callback(
    monkeypatch: pytest.MonkeyPatch, callback: str, module_name: str, installed_module: ModuleType
) -> Requirement:
    commands: Final[list[list[str]]] = []

    def fake_install(command: list[str]) -> None:
        commands.append(command)
        monkeypatch.setitem(sys.modules, module_name, installed_module)

    monkeypatch.setitem(sys.modules, module_name, None)
    monkeypatch.setattr(litellm_logging.subprocess, "check_call", fake_install)
    set_callbacks([callback])

    (command,) = commands
    assert command[:-1] == [sys.executable, "-m", "pip", "install"]
    return Requirement(command[-1])


def _exact_version(requirement: Requirement) -> str:
    (specifier,) = requirement.specifier
    assert specifier.operator == "=="
    assert "*" not in specifier.version
    return specifier.version


def test_missing_sentry_sdk_installs_one_exact_version_the_proxy_supports(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentry_sdk

    monkeypatch.setattr(sentry_sdk, "init", MagicMock())
    monkeypatch.setenv("SENTRY_DSN", "https://first@sentry.example/1")
    _reset_sentry_globals(monkeypatch)

    installed: Final = _run_missing_package_callback(monkeypatch, "sentry", "sentry_sdk", sentry_sdk)

    (supported,) = (
        requirement
        for requirement in map(Requirement, metadata.requires("litellm") or [])
        if requirement.name == "sentry-sdk"
    )
    assert canonicalize_name(installed.name) == supported.name
    assert supported.specifier.contains(_exact_version(installed))


def test_missing_slack_bolt_installs_one_exact_version(monkeypatch: pytest.MonkeyPatch) -> None:
    slack_bolt: Final = ModuleType("slack_bolt")
    app: Final = MagicMock()
    monkeypatch.setattr(slack_bolt, "App", app, raising=False)
    monkeypatch.setenv("SLACK_API_CHANNEL", "alerts")
    monkeypatch.setattr(litellm_logging, "slack_app", None)
    monkeypatch.setattr(litellm_logging, "alerts_channel", None)

    installed: Final = _run_missing_package_callback(monkeypatch, "slack", "slack_bolt", slack_bolt)

    assert canonicalize_name(installed.name) == "slack-bolt"
    assert _exact_version(installed)
    assert litellm_logging.slack_app is app.return_value


def test_use_custom_pricing_for_model():
    from litellm.litellm_core_utils.litellm_logging import use_custom_pricing_for_model

    litellm_params = {
        "custom_llm_provider": "azure",
        "input_cost_per_pixel": 10,
    }
    assert use_custom_pricing_for_model(litellm_params) == True


def test_use_custom_pricing_for_model_via_litellm_metadata():
    """Pricing in litellm_metadata.model_info must be detected.

    Generic API call routes (/messages, /responses) store model_info
    under litellm_metadata, not metadata. Regression test for #23185.
    """
    from litellm.litellm_core_utils.litellm_logging import use_custom_pricing_for_model

    litellm_params = {
        "litellm_metadata": {
            "model_info": {
                "id": "claude-sonnet-4-custom",
                "input_cost_per_token": 0.0003,
                "output_cost_per_token": 0.0015,
            },
        },
    }
    assert use_custom_pricing_for_model(litellm_params) is True


def test_use_custom_pricing_not_detected_litellm_metadata_no_pricing():
    """Should return False when litellm_metadata.model_info has no pricing keys."""
    from litellm.litellm_core_utils.litellm_logging import use_custom_pricing_for_model

    litellm_params = {
        "litellm_metadata": {
            "model_info": {"id": "some-id", "db_model": False},
        },
    }
    assert use_custom_pricing_for_model(litellm_params) is False


class _ReadCountingDict(dict[str, object]):
    def __init__(self, reads: list[str], **fields: object) -> None:
        super().__init__(**fields)
        self.reads: Final = reads

    def get(self, key: str, default: object = None) -> object:
        self.reads.append(key)
        return super().get(key, default)

    def __getitem__(self, key: str) -> object:
        self.reads.append(key)
        return super().__getitem__(key)


def test_use_custom_pricing_check_reads_only_the_fields_the_request_carries():
    from litellm.litellm_core_utils.litellm_logging import use_custom_pricing_for_model

    reads: Final[list[str]] = []
    model_info: Final = _ReadCountingDict(reads, id="some-id", db_model=False)
    metadata: Final = _ReadCountingDict(reads, model_info=model_info)
    litellm_params: Final = _ReadCountingDict(reads, custom_llm_provider="openai", api_base=None, metadata=metadata)

    assert use_custom_pricing_for_model(litellm_params) is False
    carried_fields: Final = len(litellm_params) + len(metadata) + len(model_info)
    assert len(reads) <= carried_fields, (
        f"{len(reads)} reads for a request carrying {carried_fields} fields and no pricing"
    )


def test_response_cost_calculator_uses_router_model_id_from_litellm_metadata():
    """response_cost_calculator should extract router_model_id from
    litellm_params.litellm_metadata.model_info.id when the result object
    does not carry _hidden_params (e.g. ResponsesAPIResponse from /v1/responses
    streaming). Regression test for custom pricing on streaming responses."""
    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import ResponsesAPIResponse

    custom_model_id = "gpt-5-custom-pricing"
    custom_input_cost = 125.0
    custom_output_cost = 10.0

    litellm.register_model(
        model_cost={
            custom_model_id: {
                "input_cost_per_token": custom_input_cost,
                "output_cost_per_token": custom_output_cost,
                "max_tokens": 128000,
                "max_input_tokens": 128000,
                "max_output_tokens": 16384,
                "litellm_provider": "openai",
            }
        }
    )

    try:
        logging_obj = LiteLLMLoggingObj(
            model="gpt-5",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
            call_type="aresponses",
            start_time=time.time(),
            litellm_call_id="test-123",
            function_id="test-fn",
        )

        logging_obj.update_environment_variables(
            model="gpt-5",
            user="",
            optional_params={},
            litellm_params={
                "api_base": "",
                "litellm_metadata": {
                    "model_info": {
                        "id": custom_model_id,
                        "input_cost_per_token": custom_input_cost,
                        "output_cost_per_token": custom_output_cost,
                    },
                },
            },
        )

        response_obj = ResponsesAPIResponse(
            id="resp_abc",
            created_at=1234567890,
            model="gpt-5",
            output=[],
            usage={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
        )

        cost = logging_obj.response_cost_calculator(result=response_obj)

        assert cost is not None, "Cost should not be None"
        expected_cost = (10 * custom_input_cost) + (5 * custom_output_cost)
        assert cost == pytest.approx(expected_cost), f"Expected {expected_cost}, got {cost}"
    finally:
        litellm.model_cost.pop(custom_model_id, None)


def test_logging_success_path_reads_custom_pydantic_hidden_params() -> None:
    class CustomLLMResponse(BaseModel):
        _hidden_params = {"response_cost": 0.25, "custom_field": "preserved"}

    response: Final = CustomLLMResponse()
    logging_obj: Final = _make_dict_logging_obj()
    metadata: Final[dict[str, object]] = {"request_tag": "preserved"}
    logging_obj.model_call_details["litellm_params"] = {"metadata": metadata}

    with (
        patch.object(
            logging_obj,
            "_build_standard_logging_payload",
            return_value={"response_cost": 0.25},
        ),
        patch("litellm.litellm_core_utils.litellm_logging.emit_standard_logging_payload"),
        patch.object(logging_obj, "_is_recognized_call_type_for_logging", return_value=True),
        patch.object(logging_obj, "_transform_usage_objects", side_effect=lambda result: result),
    ):
        logging_obj.success_handler(
            result=response,
            start_time=time.time(),
            end_time=time.time(),
        )

    assert logging_obj.model_call_details["response_cost"] == 0.25
    assert metadata == {
        "request_tag": "preserved",
        "hidden_params": {"response_cost": 0.25, "custom_field": "preserved"},
    }


UNPRICED_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a5md7k8bk571"


def _unpriced_bedrock_arn_warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        record.getMessage()
        for record in caplog.records
        if record.name == "LiteLLM" and "priced at $0" in record.getMessage()
    )


@pytest.mark.parametrize(
    ("litellm_params", "model_info", "warns"),
    [
        ({"model": f"bedrock/converse/{UNPRICED_PROFILE_ARN}"}, {}, True),
        (
            {"model": f"bedrock/converse/{UNPRICED_PROFILE_ARN}"},
            {"base_model": "anthropic.claude-haiku-5-5-typo"},
            True,
        ),
        ({"model": "bedrock/converse/my-claude", "model_id": UNPRICED_PROFILE_ARN}, {}, True),
        ({"model": f"bedrock/converse/{UNPRICED_PROFILE_ARN}"}, {"base_model": "us.anthropic.claude-haiku-5-5"}, False),
        (
            {
                "model": f"bedrock/converse/{UNPRICED_PROFILE_ARN}",
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            },
            {},
            False,
        ),
    ],
    ids=[
        "no-base_model",
        "unpriced-base_model",
        "profile-arn-as-model_id",
        "priced-base_model",
        "explicitly-free-custom-pricing",
    ],
)
def test_every_call_logged_at_zero_through_an_unpriced_bedrock_arn_warns_with_its_own_reason(
    litellm_params: dict[str, object],
    model_info: dict[str, object],
    warns: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "claude-arn",
                "litellm_params": {"aws_region_name": "us-east-1", **litellm_params},
                "model_info": model_info,
            }
        ]
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        costs: Final = tuple(
            router.completion(
                model="claude-arn", messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
            )._hidden_params["response_cost"]
            for _ in range(2)
        )

    warnings: Final = _unpriced_bedrock_arn_warnings(caplog)
    assert len(warnings) == (len(costs) if warns else 0)
    assert all(f"Bedrock ARN '{UNPRICED_PROFILE_ARN}'" in warning for warning in warnings)
    assert all('reason="unpriced_bedrock_arn"' in warning for warning in warnings)
    assert all(cost == 0.0 for cost in costs) or not warns


def test_every_call_through_a_bedrock_arn_registered_with_only_a_multiplier_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model: Final = f"bedrock/converse/{UNPRICED_PROFILE_ARN}"
    litellm.register_model(
        {model: {"regional_processing_uplift_multiplier_us": 1.1, "litellm_provider": "bedrock", "mode": "chat"}}
    )
    router: Final = litellm.Router(
        model_list=[{"model_name": "claude-arn", "litellm_params": {"model": model, "aws_region_name": "us-east-1"}}]
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        costs: Final = tuple(
            router.completion(
                model="claude-arn", messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
            )._hidden_params["response_cost"]
            for _ in range(2)
        )

    warnings: Final = _unpriced_bedrock_arn_warnings(caplog)
    assert costs == (0.0, 0.0)
    assert len(warnings) == len(costs)
    assert all(f"Bedrock ARN '{UNPRICED_PROFILE_ARN}'" in warning for warning in warnings)


def test_every_sdk_call_through_an_unpriced_bedrock_arn_warns_though_its_cost_cannot_be_calculated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        costs: Final = tuple(
            litellm.completion(
                model=f"bedrock/converse/{UNPRICED_PROFILE_ARN}",
                messages=[{"role": "user", "content": "hi"}],
                aws_region_name="us-east-1",
                mock_response=ModelResponse(
                    model=UNPRICED_PROFILE_ARN, usage=Usage(prompt_tokens=15, completion_tokens=14, total_tokens=29)
                ),
            )._hidden_params.get("response_cost")
            for _ in range(2)
        )

    warnings: Final = _unpriced_bedrock_arn_warnings(caplog)
    assert not any(costs)
    assert len(warnings) == len(costs)
    assert all(f"Bedrock ARN '{UNPRICED_PROFILE_ARN}'" in warning for warning in warnings)
    assert all('reason="unpriced_bedrock_arn"' in warning for warning in warnings)


def test_an_sdk_call_through_a_bedrock_arn_with_zero_per_call_rates_is_not_flagged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        response: Final = litellm.completion(
            model=f"bedrock/converse/{UNPRICED_PROFILE_ARN}",
            messages=[{"role": "user", "content": "hi"}],
            aws_region_name="us-east-1",
            input_cost_per_token=0,
            output_cost_per_token=0,
            mock_response=ModelResponse(
                model=UNPRICED_PROFILE_ARN, usage=Usage(prompt_tokens=15, completion_tokens=14, total_tokens=29)
            ),
        )

    assert response._hidden_params.get("response_cost") == 0.0
    assert _unpriced_bedrock_arn_warnings(caplog) == ()


class TestZeroCostDiagnostic:
    DEPLOYMENT_ID: Final = "lit7898-query-only-priced-deployment"
    MODEL_GROUP: Final = "query-only-priced-chat"
    QUERY_ONLY_PRICING: Final = {"input_cost_per_query": 0.00042}
    PER_SECOND_PRICING: Final = {"cost_per_second": 0.00042}
    FREE_PRICING: Final = {"input_cost_per_token": 0, "output_cost_per_token": 0}

    @pytest.fixture(params=["query_only", "free"])
    def deployment_pricing(self, request: pytest.FixtureRequest) -> Iterator[Mapping[str, float]]:
        pricing: Final = self.QUERY_ONLY_PRICING if request.param == "query_only" else self.FREE_PRICING
        litellm.register_model(model_cost={self.DEPLOYMENT_ID: pricing}, persist_across_reloads=False)
        try:
            yield pricing
        finally:
            litellm.model_cost.pop(self.DEPLOYMENT_ID, None)

    def _logging_obj(
        self,
        pricing: Mapping[str, object],
        stream: bool = False,
        model: str = "openai/gpt-5.4-nano",
        call_type: str = "completion",
        deployment_id: str | None = DEPLOYMENT_ID,
        custom_llm_provider: str = "openai",
    ) -> LitellmLogging:
        logging_obj: Final = LitellmLogging(
            model=model,
            messages=[{"role": "user", "content": "Hi"}],
            stream=stream,
            call_type=call_type,
            start_time=time.time(),
            litellm_call_id="lit7898",
            function_id="fn",
        )
        self._route_to_deployment(
            logging_obj, pricing, model=model, deployment_id=deployment_id, custom_llm_provider=custom_llm_provider
        )
        return logging_obj

    def _route_to_deployment(
        self,
        logging_obj: LitellmLogging,
        pricing: Mapping[str, object],
        model: str = "openai/gpt-5.4-nano",
        deployment_id: str | None = DEPLOYMENT_ID,
        custom_llm_provider: str = "openai",
    ) -> None:
        model_info: Final = pricing if deployment_id is None else {"id": deployment_id, **pricing}
        logging_obj.update_environment_variables(
            model=model,
            user="",
            optional_params={},
            litellm_params={"metadata": {"model_group": self.MODEL_GROUP, "model_info": model_info}},
            custom_llm_provider=custom_llm_provider,
        )

    @staticmethod
    def _response(
        usage: litellm.Usage | None = None, model: str = "gpt-5.4-nano", **hidden_params: object
    ) -> ModelResponse:
        response: Final = ModelResponse(
            model=model,
            choices=[litellm.Choices(message=litellm.Message(role="assistant", content="hello"))],
            usage=usage,
        )
        response._hidden_params = {"custom_llm_provider": "openai", **hidden_params}
        return response

    @staticmethod
    def _zero_cost_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
        return [
            record.getMessage()
            for record in caplog.records
            if record.name == "LiteLLM" and record.levelno == logging.WARNING and "priced at $0" in record.getMessage()
        ]

    def _assert_flagged(self, logging_obj: LitellmLogging, caplog: pytest.LogCaptureFixture) -> None:
        assert logging_obj.model_call_details["zero_cost_diagnostic"] == {
            "reason": "missing_pricing_key",
            "pricing_model": self.DEPLOYMENT_ID,
            "missing_pricing_keys": ("input_cost_per_token", "output_cost_per_token"),
        }
        warnings: Final = self._zero_cost_warnings(caplog)
        assert len(warnings) == 1
        assert f"model_group={self.MODEL_GROUP}" in warnings[0]
        assert f"pricing entry '{self.DEPLOYMENT_ID}' has no input_cost_per_token, output_cost_per_token" in warnings[0]

    def test_zero_cost_with_a_missing_rate_warns_once_and_is_recorded(
        self, deployment_pricing: Mapping[str, float], caplog: pytest.LogCaptureFixture
    ) -> None:
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        logging_obj: Final = self._logging_obj(deployment_pricing)

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            first_cost: Final = logging_obj.response_cost_calculator(result=self._response(usage))
            second_cost: Final = logging_obj.response_cost_calculator(result=self._response(usage))

        assert first_cost == 0.0
        assert second_cost == 0.0
        if deployment_pricing is self.FREE_PRICING:
            assert logging_obj.model_call_details["zero_cost_diagnostic"] is None
            assert self._zero_cost_warnings(caplog) == []
            return
        self._assert_flagged(logging_obj, caplog)

    def test_usage_less_stream_chunk_does_not_hide_the_final_response_diagnostic(
        self, deployment_pricing: Mapping[str, float], caplog: pytest.LogCaptureFixture
    ) -> None:
        usage: Final = litellm.Usage(prompt_tokens=8, completion_tokens=2, total_tokens=10)
        logging_obj: Final = self._logging_obj(deployment_pricing, stream=True)

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            logging_obj.response_cost_calculator(result=self._response(usage=None))
            logging_obj.response_cost_calculator(result=self._response(usage))

        if deployment_pricing is self.FREE_PRICING:
            assert logging_obj.model_call_details["zero_cost_diagnostic"] is None
            assert self._zero_cost_warnings(caplog) == []
            return
        self._assert_flagged(logging_obj, caplog)

    def test_terminal_responses_stream_event_is_judged_by_its_inner_response(
        self, deployment_pricing: Mapping[str, float], caplog: pytest.LogCaptureFixture
    ) -> None:
        logging_obj: Final = self._logging_obj(deployment_pricing, stream=True, call_type="aresponses")
        event: Final = ResponseCompletedEvent(
            type="response.completed",
            response=ResponsesAPIResponse(
                id="resp-lit7898",
                created_at=1,
                object="response",
                status="completed",
                model="gpt-5.4-nano",
                output=[],
                usage=ResponseAPIUsage(input_tokens=10, output_tokens=20, total_tokens=30),
            ),
        )

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            cost: Final = logging_obj.response_cost_calculator(result=event)

        assert cost == 0.0
        if deployment_pricing is self.FREE_PRICING:
            assert logging_obj.model_call_details["zero_cost_diagnostic"] is None
            assert self._zero_cost_warnings(caplog) == []
            return
        self._assert_flagged(logging_obj, caplog)

    def test_precomputed_zero_hidden_cost_is_flagged_and_lands_in_the_payload(
        self, deployment_pricing: Mapping[str, float], caplog: pytest.LogCaptureFixture
    ) -> None:
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        logging_obj: Final = self._logging_obj(deployment_pricing)
        response: Final = self._response(usage, response_cost=0.0, model_id=self.DEPLOYMENT_ID)

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            logging_obj._process_hidden_params_and_response_cost(
                response, start_time=datetime.datetime.now(), end_time=datetime.datetime.now()
            )

        payload: Final = logging_obj.model_call_details["standard_logging_object"]
        assert payload["response_cost"] == 0.0
        if deployment_pricing is self.FREE_PRICING:
            assert payload["zero_cost_diagnostic"] is None
            assert self._zero_cost_warnings(caplog) == []
            return
        self._assert_flagged(logging_obj, caplog)
        assert payload["zero_cost_diagnostic"] == logging_obj.model_call_details["zero_cost_diagnostic"]

    def test_uncomputed_hidden_cost_is_not_a_zero_cost(
        self, deployment_pricing: Mapping[str, float], caplog: pytest.LogCaptureFixture
    ) -> None:
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        logging_obj: Final = self._logging_obj(deployment_pricing)
        response: Final = self._response(usage, response_cost=None, model_id=self.DEPLOYMENT_ID)

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            logging_obj._process_hidden_params_and_response_cost(
                response, start_time=datetime.datetime.now(), end_time=datetime.datetime.now()
            )

        assert logging_obj.model_call_details["standard_logging_object"]["zero_cost_diagnostic"] is None
        assert self._zero_cost_warnings(caplog) == []

    def test_response_served_from_the_cache_at_no_charge_stays_silent(
        self, deployment_pricing: Mapping[str, float], caplog: pytest.LogCaptureFixture
    ) -> None:
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        logging_obj: Final = self._logging_obj(deployment_pricing)
        response: Final = self._response(usage, response_cost=0.0, cache_hit=True, model_id=self.DEPLOYMENT_ID)

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            cost: Final = logging_obj.response_cost_calculator(result=response)

        assert cost == 0.0
        assert logging_obj.model_call_details["zero_cost_diagnostic"] is None
        assert self._zero_cost_warnings(caplog) == []

    def test_unbilled_read_route_with_usage_stays_silent(
        self, deployment_pricing: Mapping[str, float], caplog: pytest.LogCaptureFixture
    ) -> None:
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        logging_obj: Final = self._logging_obj(deployment_pricing, call_type="aget_responses")
        response: Final = self._response(usage, response_cost=0.0, model_id=self.DEPLOYMENT_ID)

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            logging_obj._process_hidden_params_and_response_cost(
                response, start_time=datetime.datetime.now(), end_time=datetime.datetime.now()
            )

        assert logging_obj.model_call_details["standard_logging_object"]["zero_cost_diagnostic"] is None
        assert self._zero_cost_warnings(caplog) == []

    def test_unmapped_model_that_fails_cost_calculation_stays_silent(self, caplog: pytest.LogCaptureFixture) -> None:
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        logging_obj: Final = self._logging_obj(
            {}, model="openai/lit7898-unmapped-model", deployment_id="lit7898-unmapped-deployment"
        )

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            cost: Final = logging_obj.response_cost_calculator(
                result=self._response(usage, model="lit7898-unmapped-model")
            )

        assert cost is None
        assert logging_obj.model_call_details["response_cost_failure_debug_information"] is not None
        assert logging_obj.model_call_details.get("zero_cost_diagnostic") is None
        assert self._zero_cost_warnings(caplog) == []

    def test_malformed_usage_never_raises_out_of_the_cost_calculator(
        self, deployment_pricing: Mapping[str, float], caplog: pytest.LogCaptureFixture
    ) -> None:
        logging_obj: Final = self._logging_obj(deployment_pricing)

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            cost: Final = logging_obj.response_cost_calculator(
                result={"model": "gpt-5.4-nano", "usage": {"prompt_tokens": "n/a", "completion_tokens": 3}}
            )

        assert cost is None
        assert logging_obj.model_call_details.get("zero_cost_diagnostic") is None
        assert self._zero_cost_warnings(caplog) == []

    def test_usage_less_evaluation_between_two_zero_cost_findings_does_not_warn_twice(
        self, deployment_pricing: Mapping[str, float], caplog: pytest.LogCaptureFixture
    ) -> None:
        usage: Final = litellm.Usage(prompt_tokens=8, completion_tokens=2, total_tokens=10)
        logging_obj: Final = self._logging_obj(deployment_pricing, stream=True, call_type="anthropic_messages")

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            logging_obj.response_cost_calculator(result=self._response(usage=None))
            logging_obj.response_cost_calculator(result=self._response(usage))
            logging_obj.response_cost_calculator(result=self._response(usage=None))
            logging_obj.response_cost_calculator(result=self._response(usage))

        if deployment_pricing is self.FREE_PRICING:
            assert logging_obj.model_call_details["zero_cost_diagnostic"] is None
            assert self._zero_cost_warnings(caplog) == []
            return
        self._assert_flagged(logging_obj, caplog)

    def test_retry_that_prices_clears_the_diagnostic_and_a_later_zero_cost_is_recorded_silently(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        priced_id: Final = "lit7898-priced-deployment"
        priced_pricing: Final = {"input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06}
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        litellm.register_model(
            model_cost={self.DEPLOYMENT_ID: self.QUERY_ONLY_PRICING, priced_id: priced_pricing},
            persist_across_reloads=False,
        )
        try:
            logging_obj: Final = self._logging_obj(self.QUERY_ONLY_PRICING)
            with caplog.at_level(logging.WARNING, logger="LiteLLM"):
                assert logging_obj.response_cost_calculator(result=self._response(usage)) == 0.0
                self._assert_flagged(logging_obj, caplog)

                self._route_to_deployment(logging_obj, priced_pricing, deployment_id=priced_id)
                assert logging_obj.response_cost_calculator(result=self._response(usage)) == pytest.approx(5e-05)
                assert logging_obj.model_call_details["zero_cost_diagnostic"] is None

                self._route_to_deployment(logging_obj, self.QUERY_ONLY_PRICING)
                assert logging_obj.response_cost_calculator(result=self._response(usage)) == 0.0

            assert logging_obj.model_call_details["zero_cost_diagnostic"]["reason"] == "missing_pricing_key"
            assert len(self._zero_cost_warnings(caplog)) == 1
        finally:
            litellm.model_cost.pop(self.DEPLOYMENT_ID, None)
            litellm.model_cost.pop(priced_id, None)

    def test_one_request_evaluated_against_two_cost_map_entries_warns_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        dated_model: Final = "lit7898-nano-2026-03-17"
        requested_model: Final = "lit7898-nano"
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        cost_map_entry: Final = {"litellm_provider": "openai", "mode": "chat", **self.QUERY_ONLY_PRICING}
        litellm.register_model(
            model_cost={dated_model: cost_map_entry, requested_model: cost_map_entry}, persist_across_reloads=False
        )
        try:
            logging_obj: Final = self._logging_obj(
                {}, model=f"openai/{requested_model}", deployment_id="lit7898-cost-map-deployment"
            )
            with caplog.at_level(logging.WARNING, logger="LiteLLM"):
                assert logging_obj.response_cost_calculator(result=self._response(usage, model=dated_model)) == 0.0
                assert logging_obj.response_cost_calculator(result=self._response(usage, model=requested_model)) == 0.0

            assert logging_obj.model_call_details["zero_cost_diagnostic"]["pricing_model"] == requested_model
            warnings: Final = self._zero_cost_warnings(caplog)
            assert len(warnings) == 1
            assert f"pricing entry '{dated_model}' has no input_cost_per_token, output_cost_per_token" in warnings[0]
        finally:
            litellm.model_cost.pop(dated_model, None)
            litellm.model_cost.pop(requested_model, None)

    def test_free_deployment_without_a_router_id_is_judged_by_its_own_pricing(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        global_model: Final = "lit7898-priced-global"
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        litellm.register_model(
            model_cost={
                global_model: {
                    "litellm_provider": "openai",
                    "mode": "chat",
                    "input_cost_per_token": 1e-06,
                    "output_cost_per_token": 2e-06,
                }
            },
            persist_across_reloads=False,
        )
        try:
            logging_obj: Final = self._logging_obj(self.FREE_PRICING, model=global_model, deployment_id=None)
            response: Final = self._response(usage, model=global_model, response_cost=0.0)
            with caplog.at_level(logging.WARNING, logger="LiteLLM"):
                logging_obj._process_hidden_params_and_response_cost(
                    response, start_time=datetime.datetime.now(), end_time=datetime.datetime.now()
                )
            assert logging_obj.model_call_details["zero_cost_diagnostic"] is None
            assert self._zero_cost_warnings(caplog) == []
        finally:
            litellm.model_cost.pop(global_model, None)

    def test_cache_hit_priced_for_saved_cost_stays_silent(
        self, deployment_pricing: Mapping[str, float], caplog: pytest.LogCaptureFixture
    ) -> None:
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        logging_obj: Final = self._logging_obj(deployment_pricing)
        logging_obj.model_call_details["cache_hit"] = True

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            assert logging_obj.response_cost_calculator(result=self._response(usage), cache_hit=False) == 0.0

        assert logging_obj.model_call_details["zero_cost_diagnostic"] is None
        assert self._zero_cost_warnings(caplog) == []

    def test_per_second_priced_deployment_bills_the_call_duration_and_stays_silent(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        per_second_id: Final = "lit8315-per-second-priced-deployment"
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        litellm.register_model(model_cost={per_second_id: self.PER_SECOND_PRICING}, persist_across_reloads=False)
        try:
            logging_obj: Final = self._logging_obj(self.PER_SECOND_PRICING, deployment_id=per_second_id)
            response: Final = self._response(usage)
            response._response_ms = 1000.0
            with caplog.at_level(logging.WARNING, logger="LiteLLM"):
                assert logging_obj.response_cost_calculator(result=response) == pytest.approx(0.00042)

            assert logging_obj.model_call_details["zero_cost_diagnostic"] is None
            assert self._zero_cost_warnings(caplog) == []
        finally:
            litellm.model_cost.pop(per_second_id, None)

    @pytest.mark.parametrize("spilled_over", [True, False])
    def test_ptu_deployment_is_judged_by_the_entry_the_calculator_priced_with(
        self, spilled_over: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        router_model_id: Final = "lit7898-ptu-router-model-id"
        served_model: Final = "azure/lit7898-ptu-served-model"
        ptu_model_info: Final = {
            "team_id": "team-1",
            "ptu_count": 100,
            "cost_per_ptu_per_hour": 1.0,
            "ptu_effective_from": "2026-01-01",
            **self.FREE_PRICING,
        }
        usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        litellm.register_model(
            model_cost={
                router_model_id: {**self.FREE_PRICING, "litellm_provider": "azure", "mode": "chat"},
                served_model: {**self.QUERY_ONLY_PRICING, "litellm_provider": "azure", "mode": "chat"},
            },
            persist_across_reloads=False,
        )
        monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "True")
        try:
            logging_obj: Final = self._logging_obj(
                ptu_model_info, model=served_model, deployment_id=router_model_id, custom_llm_provider="azure"
            )
            spillover_headers: Final = {"llm_provider-x-ms-is-spilled-over": "true"} if spilled_over else {}
            response: Final = self._response(
                usage, model=served_model, custom_llm_provider="azure", additional_headers=spillover_headers
            )
            with caplog.at_level(logging.WARNING, logger="LiteLLM"):
                assert logging_obj.response_cost_calculator(result=response) == 0.0

            warnings: Final = self._zero_cost_warnings(caplog)
            if not spilled_over:
                assert logging_obj.model_call_details.get("zero_cost_diagnostic") is None
                assert warnings == []
                return
            assert logging_obj.model_call_details["zero_cost_diagnostic"] == {
                "reason": "missing_pricing_key",
                "pricing_model": served_model,
                "missing_pricing_keys": ("input_cost_per_token", "output_cost_per_token"),
            }
            assert len(warnings) == 1
            assert f"pricing entry '{served_model}' has no input_cost_per_token, output_cost_per_token" in warnings[0]
        finally:
            litellm.model_cost.pop(router_model_id, None)
            litellm.model_cost.pop(served_model, None)

    @pytest.mark.parametrize(
        ("attribution", "spilled_over", "expected_cost"),
        [
            pytest.param("True", False, 0.0, id="reserved-capacity-covers-the-request"),
            pytest.param("True", True, 10 * 0.002 + 20 * 0.002, id="spillover-bills-the-served-model"),
            pytest.param("", False, 10 * 0.001 + 20 * 0.001, id="attribution-off-bills-the-deployment-price"),
        ],
    )
    def test_ptu_deployment_carrying_a_price_bills_per_token_only_outside_its_reservation(
        self, attribution: str, spilled_over: bool, expected_cost: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        router_model_id: Final = "ptu-priced-router-model-id"
        served_model: Final = "azure/ptu-priced-served-model"
        deployment_price: Final = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.001}
        ptu_model_info: Final = {
            "team_id": "team-1",
            "ptu_count": 100,
            "cost_per_ptu_per_hour": 1.0,
            "ptu_effective_from": "2026-01-01",
            **deployment_price,
        }
        litellm.register_model(
            model_cost={
                router_model_id: {**deployment_price, "litellm_provider": "azure", "mode": "chat"},
                served_model: {
                    "input_cost_per_token": 0.002,
                    "output_cost_per_token": 0.002,
                    "litellm_provider": "azure",
                    "mode": "chat",
                },
            },
            persist_across_reloads=False,
        )
        monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", attribution)
        try:
            logging_obj: Final = self._logging_obj(
                ptu_model_info, model=served_model, deployment_id=router_model_id, custom_llm_provider="azure"
            )
            response: Final = self._response(
                litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
                model=served_model,
                custom_llm_provider="azure",
                additional_headers={"llm_provider-x-ms-is-spilled-over": "true"} if spilled_over else {},
            )

            assert logging_obj.response_cost_calculator(result=response) == pytest.approx(expected_cost)
            assert logging_obj.is_usage_explicitly_free(response) is (expected_cost == 0.0)

            search_and_rerank_fee: Final = 0.25
            logging_obj.model_call_details["additional_response_cost"] = search_and_rerank_fee
            assert logging_obj.response_cost_calculator(result=response) == pytest.approx(
                expected_cost + search_and_rerank_fee
            )
        finally:
            litellm.model_cost.pop(router_model_id, None)
            litellm.model_cost.pop(served_model, None)


class TestPerSecondMessagesCost:
    DEPLOYMENT_ID: Final = "per-second-priced-deployment"
    MODEL_GROUP: Final = "per-second-priced-claude"
    RATE: Final = 0.00042
    PER_SECOND_PRICING: Final = {"input_cost_per_second": RATE, "output_cost_per_second": RATE}
    MESSAGES_RESPONSE: Final = {
        "id": "msg_per-second-call",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "Hi there friend"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }

    @pytest.fixture(autouse=True)
    def registered_deployment(self) -> Iterator[None]:
        litellm.register_model(model_cost={self.DEPLOYMENT_ID: self.PER_SECOND_PRICING}, persist_across_reloads=False)
        try:
            yield
        finally:
            litellm.model_cost.pop(self.DEPLOYMENT_ID, None)

    def _routed_messages_call(
        self, *, stream: bool, received_seconds_before_start: float | None = None
    ) -> LitellmLogging:
        started: Final = datetime.datetime.now()
        proxy_receive_stamp: Final = (
            {}
            if received_seconds_before_start is None
            else {
                "litellm_received_at": (started - datetime.timedelta(seconds=received_seconds_before_start)).astimezone(
                    datetime.timezone.utc
                )
            }
        )
        logging_obj: Final = LitellmLogging(
            model=self.MODEL_GROUP,
            messages=[{"role": "user", "content": "Say hi in three words"}],
            stream=stream,
            call_type="anthropic_messages",
            start_time=started,
            litellm_call_id="per-second-call",
            function_id="fn",
            kwargs={"model": self.MODEL_GROUP},
        )
        logging_obj.update_from_kwargs(
            kwargs={
                "model": "anthropic/claude-haiku-5-5",
                "litellm_metadata": {
                    "deployment": "anthropic/claude-haiku-5-5",
                    "model_info": {"id": self.DEPLOYMENT_ID},
                    **proxy_receive_stamp,
                },
            },
            model="claude-haiku-5-5",
            optional_params={"max_tokens": 32},
            litellm_params={
                "preset_cache_key": None,
                "stream_response": {},
                "model_info": None,
                **self.PER_SECOND_PRICING,
                "max_tokens": 32,
            },
            custom_llm_provider="anthropic",
        )
        return logging_obj

    @staticmethod
    def _response_handed_back_after(logging_obj: LitellmLogging, seconds: float) -> None:
        started: Final = logging_obj.start_time
        update_response_metadata(
            result=dict(TestPerSecondMessagesCost.MESSAGES_RESPONSE),
            logging_obj=logging_obj,
            model="claude-haiku-5-5",
            kwargs={},
            start_time=started,
            end_time=started + datetime.timedelta(seconds=seconds),
        )

    def test_messages_call_prices_the_reported_response_time_however_late_the_cost_is_read(self) -> None:
        logging_obj: Final = self._routed_messages_call(stream=False)
        self._response_handed_back_after(logging_obj, seconds=1.0)
        result: Final = logging_obj._handle_anthropic_messages_response_logging(result=dict(self.MESSAGES_RESPONSE))
        cost_for_the_response_header: Final = logging_obj._response_cost_calculator(result=result)
        logging_obj.model_call_details["end_time"] = logging_obj.start_time + datetime.timedelta(seconds=1.5)
        cost_for_the_spend_log: Final = logging_obj._response_cost_calculator(result=result)

        assert cost_for_the_response_header == pytest.approx(self.RATE)
        assert cost_for_the_spend_log == pytest.approx(self.RATE)

    def test_messages_call_bills_from_logging_setup_not_from_proxy_receive(self) -> None:
        logging_obj: Final = self._routed_messages_call(stream=False, received_seconds_before_start=2.0)
        self._response_handed_back_after(logging_obj, seconds=1.0)
        result: Final = logging_obj._handle_anthropic_messages_response_logging(result=dict(self.MESSAGES_RESPONSE))

        assert logging_obj.response_timing_metrics["_response_ms"] == pytest.approx(3000)
        assert logging_obj._response_cost_calculator(result=result) == pytest.approx(self.RATE)

    def test_streamed_messages_call_bills_the_whole_stream_not_the_first_byte(self) -> None:
        logging_obj: Final = self._routed_messages_call(stream=True)
        self._response_handed_back_after(logging_obj, seconds=0.25)
        logging_obj.model_call_details["end_time"] = logging_obj.start_time + datetime.timedelta(seconds=1.0)
        result: Final = logging_obj._handle_anthropic_messages_response_logging(result=dict(self.MESSAGES_RESPONSE))

        assert logging_obj._response_cost_calculator(result=result) == pytest.approx(self.RATE)


class TestGetRouterModelId:
    """Tests for the get_router_model_id helper method."""

    def test_returns_id_from_litellm_metadata(self, logging_obj):
        """Should extract model_info.id from litellm_metadata."""
        logging_obj.litellm_params = {
            "litellm_metadata": {
                "model_info": {"id": "custom-deploy-1"},
            },
        }
        assert logging_obj.get_router_model_id() == "custom-deploy-1"

    def test_returns_id_from_metadata(self, logging_obj):
        """Should fall back to metadata when litellm_metadata has no model_info."""
        logging_obj.litellm_params = {
            "metadata": {
                "model_info": {"id": "custom-deploy-2"},
            },
        }
        assert logging_obj.get_router_model_id() == "custom-deploy-2"

    def test_prefers_litellm_metadata_over_metadata(self, logging_obj):
        """litellm_metadata should take priority over metadata."""
        logging_obj.litellm_params = {
            "litellm_metadata": {
                "model_info": {"id": "from-litellm-meta"},
            },
            "metadata": {
                "model_info": {"id": "from-meta"},
            },
        }
        assert logging_obj.get_router_model_id() == "from-litellm-meta"

    def test_returns_none_when_no_model_info(self, logging_obj):
        """Should return None when no model_info is present."""
        logging_obj.litellm_params = {"api_base": ""}
        assert logging_obj.get_router_model_id() is None

    def test_falls_back_to_original_model_id_when_clone_is_unregistered(self, logging_obj):
        """A forwarded-credential clone has a new unregistered id; price it by its source."""
        litellm.model_cost["configured-deploy-1"] = {
            "input_cost_per_token": 1e-06,
            "output_cost_per_token": 2e-06,
            "litellm_provider": "anthropic",
            "mode": "chat",
        }
        logging_obj.litellm_params = {
            "litellm_metadata": {
                "model_info": {
                    "id": "request-scoped-clone-1",
                    "original_model_id": "configured-deploy-1",
                },
            },
        }
        try:
            assert logging_obj.get_router_model_id() == "configured-deploy-1"
        finally:
            litellm.model_cost.pop("configured-deploy-1", None)

    def test_prefers_a_registered_clone_id_over_the_original(self, logging_obj):
        """When the clone's own pricing is registered, keep using it."""
        litellm.model_cost["registered-clone-1"] = {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "litellm_provider": "anthropic",
            "mode": "chat",
        }
        logging_obj.litellm_params = {
            "litellm_metadata": {
                "model_info": {
                    "id": "registered-clone-1",
                    "original_model_id": "configured-deploy-1",
                },
            },
        }
        try:
            assert logging_obj.get_router_model_id() == "registered-clone-1"
        finally:
            litellm.model_cost.pop("registered-clone-1", None)

    def test_returns_clone_id_when_neither_id_is_registered(self, logging_obj):
        logging_obj.litellm_params = {
            "litellm_metadata": {
                "model_info": {
                    "id": "unknown-clone-1",
                    "original_model_id": "unknown-configured-1",
                },
            },
        }
        assert logging_obj.get_router_model_id() == "unknown-clone-1"

    def test_returns_none_when_no_litellm_params(self):
        """Should return None when litellm_params is not set."""
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        obj = LiteLLMLoggingObj(
            model="test",
            messages=[],
            stream=False,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="x",
            function_id="x",
        )
        # litellm_params exists but is empty by default
        assert obj.get_router_model_id() is None


class TestGetRouterDeploymentModelInfo:
    """Pricing a deployment registered under its own model_info.id."""

    def test_returns_registered_deployment_pricing(self, logging_obj) -> None:
        deployment_id = "deploy-zero-cost-1"
        litellm.model_cost[deployment_id] = {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "input_cost_per_token_batches": 0.0,
            "output_cost_per_token_batches": 0.0,
            "litellm_provider": "vertex_ai",
            "mode": "chat",
        }
        logging_obj.litellm_params = {"litellm_metadata": {"model_info": {"id": deployment_id}}}
        try:
            info = logging_obj.get_router_deployment_model_info()
            assert info is not None
            assert info["input_cost_per_token"] == 0.0
            assert info["output_cost_per_token_batches"] == 0.0
        finally:
            litellm.model_cost.pop(deployment_id, None)

    def test_returns_none_for_unregistered_deployment(self, logging_obj) -> None:
        logging_obj.litellm_params = {"litellm_metadata": {"model_info": {"id": "deploy-never-registered"}}}
        assert logging_obj.get_router_deployment_model_info() is None

    def test_returns_none_when_deployment_registered_without_pricing(self, logging_obj) -> None:
        """The router registers an entry for EVERY deployment, priced or not.

        get_model_info fills absent costs with 0, so consulting it directly would
        hand back free pricing for an ordinary deployment and bill its batches $0.
        """
        deployment_id = "deploy-no-pricing-1"
        litellm.register_model(
            model_cost={deployment_id: {"id": deployment_id, "access_groups": ["x"]}},
            persist_across_reloads=False,
        )
        logging_obj.litellm_params = {"litellm_metadata": {"model_info": {"id": deployment_id}}}
        try:
            assert litellm.get_model_info(model=deployment_id)["input_cost_per_token"] == 0
            assert logging_obj.get_router_deployment_model_info() is None
        finally:
            litellm.model_cost.pop(deployment_id, None)

    def test_a_batch_on_a_deployment_with_only_a_base_model_bills_the_base_model(self, logging_obj) -> None:
        from litellm.batches.batch_utils import batch_cost_and_usage

        base_rates: Final = {"input_cost_per_token": 0.003, "output_cost_per_token": 0.007}
        served_rates: Final = {"input_cost_per_token": 0.00001, "output_cost_per_token": 0.00002}
        litellm.register_model(
            model_cost={
                "acme-batch-base": {"litellm_provider": "openai", "mode": "chat", **base_rates},
                "acme-batch-served": {"litellm_provider": "openai", "mode": "chat", **served_rates},
            },
            persist_across_reloads=False,
        )
        deployment_id: Final = "deploy-base-model-only"
        litellm.Router(
            model_list=[
                {
                    "model_name": "batch-base",
                    "litellm_params": {"model": "openai/acme-batch-served", "api_key": "fake-key"},
                    "model_info": {"id": deployment_id, "base_model": "acme-batch-base"},
                }
            ]
        )
        logging_obj.litellm_params = {"litellm_metadata": {"model_info": {"id": deployment_id}}}
        output_line: Final = {
            "custom_id": "request-1",
            "response": {
                "status_code": 200,
                "body": {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": "acme-batch-served",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                },
            },
            "error": None,
        }
        try:
            billed: Final = batch_cost_and_usage(
                [output_line],
                "openai",
                model_name="openai/acme-batch-served",
                model_info=logging_obj.get_router_deployment_model_info(),
            )
            assert billed.cost == pytest.approx(
                10 * base_rates["input_cost_per_token"] / 2 + 4 * base_rates["output_cost_per_token"] / 2
            )
        finally:
            for key in ("acme-batch-base", "acme-batch-served", deployment_id):
                litellm.model_cost.pop(key, None)

    def test_a_batch_prices_the_base_model_from_litellm_params_under_the_deployment_provider(self) -> None:
        from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info

        azure_rate: Final = 0.004
        litellm.register_model(
            model_cost={
                "acme-batch-shared": {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.001},
                "azure/acme-batch-shared": {
                    "litellm_provider": "azure",
                    "mode": "chat",
                    "input_cost_per_token": azure_rate,
                },
            },
            persist_across_reloads=False,
        )
        deployment_id: Final = "deploy-params-base-model"
        litellm.Router(
            model_list=[
                {
                    "model_name": "batch-azure",
                    "litellm_params": {
                        "model": "azure/acme-deployment",
                        "api_key": "fake-key",
                        "api_base": "https://example.com",
                        "base_model": "acme-batch-shared",
                    },
                    "model_info": {"id": deployment_id},
                }
            ]
        )
        try:
            priced: Final = batch_pricing_model_info(
                model_id=deployment_id, deployment_model="azure/acme-deployment", base_model="acme-batch-shared"
            )
            assert priced is not None
            assert priced["input_cost_per_token"] == azure_rate
            assert batch_pricing_model_info(model_id=deployment_id, deployment_model="azure/acme-deployment") is None
            unprefixed: Final = batch_pricing_model_info(
                model_id=deployment_id,
                deployment_model="acme-deployment",
                base_model="acme-batch-shared",
                custom_llm_provider="azure",
            )
            assert unprefixed is not None
            assert unprefixed["input_cost_per_token"] == azure_rate
        finally:
            for key in ("acme-batch-shared", "azure/acme-batch-shared", deployment_id):
                litellm.model_cost.pop(key, None)

    def test_a_deployment_audio_price_bills_a_batch_at_half_of_it_over_the_cost_map_batch_rate(self) -> None:
        from litellm.cost.batch.calculator import batch_cost_calculator
        from litellm.litellm_core_utils.litellm_logging import deployment_pricing_model_info
        from litellm.types.utils import PromptTokensDetailsWrapper, Usage

        deployment_id: Final = "deploy-own-audio-price"
        audio: Final = 0.005
        litellm.Router(
            model_list=[
                {
                    "model_name": "batch-own-audio",
                    "litellm_params": {
                        "model": "openai/gpt-4o-audio-preview",
                        "api_key": "fake-key",
                        "output_cost_per_token": 0.002,
                        "input_cost_per_audio_token": audio,
                    },
                    "model_info": {"id": deployment_id},
                }
            ]
        )
        try:
            priced: Final = deployment_pricing_model_info(
                model_id=deployment_id, deployment_model="openai/gpt-4o-audio-preview"
            )
            assert priced is not None
            prompt_cost, _ = batch_cost_calculator(
                usage=Usage(
                    prompt_tokens=1000,
                    completion_tokens=0,
                    total_tokens=1000,
                    prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=300),
                ),
                model="openai/gpt-4o-audio-preview",
                model_info=priced,
            )
            assert prompt_cost == pytest.approx(700 * priced["input_cost_per_token"] / 2 + 300 * audio / 2)
        finally:
            litellm.model_cost.pop(deployment_id, None)

    def test_a_base_model_batch_above_its_long_context_batch_rate_keeps_the_standard_cache_rate(self) -> None:
        from litellm.cost.batch.calculator import batch_cost_calculator
        from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
        from litellm.types.utils import PromptTokensDetailsWrapper, Usage

        tier_batch_input: Final = 3e-6
        cache_read: Final = 1e-6
        litellm.register_model(
            model_cost={
                "acme-batch-long-context": {
                    "litellm_provider": "openai",
                    "mode": "chat",
                    "input_cost_per_token": 4e-6,
                    "output_cost_per_token": 8e-6,
                    "cache_read_input_token_cost": cache_read,
                    "input_cost_per_token_above_200k_tokens_batches": tier_batch_input,
                }
            },
            persist_across_reloads=False,
        )
        deployment_id: Final = "deploy-long-context-base-model"
        litellm.Router(
            model_list=[
                {
                    "model_name": "batch-long-context",
                    "litellm_params": {"model": "openai/acme-deployment", "api_key": "fake-key"},
                    "model_info": {"id": deployment_id, "base_model": "acme-batch-long-context"},
                }
            ]
        )
        try:
            prompt_cost, _ = batch_cost_calculator(
                usage=Usage(
                    prompt_tokens=250_000,
                    completion_tokens=0,
                    total_tokens=250_000,
                    prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400),
                ),
                model="openai/acme-deployment",
                model_info=batch_pricing_model_info(model_id=deployment_id, deployment_model="openai/acme-deployment"),
            )
            assert prompt_cost == pytest.approx(249_600 * tier_batch_input + 400 * cache_read)
        finally:
            for key in ("acme-batch-long-context", deployment_id):
                litellm.model_cost.pop(key, None)

    def test_returns_none_without_a_deployment_id(self, logging_obj) -> None:
        logging_obj.litellm_params = {"api_base": ""}
        assert logging_obj.get_router_deployment_model_info() is None

    def test_a_published_batch_rate_never_displaces_a_declared_standard_rate(self) -> None:
        """Ownership is per token direction, not per field.

        Filling the batch field from the published entry let that rate win, so a
        deployment configuring only its standard rate had batches billed at the
        published batch price instead of half the rate it configured.
        """
        from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

        model = "ft:gpt-3.5-turbo"
        published = litellm.get_model_info(model=model)
        assert published["input_cost_per_token_batches"] is not None

        deployment_id = "deploy-standard-input-only-1"
        litellm.model_cost[deployment_id] = {
            "id": deployment_id,
            "input_cost_per_token": 1e-06,
            "litellm_provider": "openai",
            "mode": "chat",
        }
        obj = LiteLLMLoggingObj(
            model=model,
            messages=[],
            stream=False,
            call_type="aretrieve_batch",
            start_time=time.time(),
            litellm_call_id="direction-ownership",
            function_id="f",
        )
        obj.litellm_params = {"litellm_metadata": {"model_info": {"id": deployment_id}}, "model": model}
        obj.model_call_details["model"] = model
        try:
            info = obj.get_router_deployment_model_info()
            assert info is not None
            assert info["input_cost_per_token"] == 1e-06
            assert info["input_cost_per_token_batches"] is None
            assert info["output_cost_per_token"] == published["output_cost_per_token"]
            assert info["output_cost_per_token_batches"] == published["output_cost_per_token_batches"]
        finally:
            litellm.model_cost.pop(deployment_id, None)

    def test_merging_does_not_mutate_the_cached_model_info(self) -> None:
        """The published-rate merge must not write into get_model_info's lru-cached dict.

        get_model_info returns the same cached object on every call, so writing
        the published rates into it poisoned every later lookup of the
        deployment id for the life of the process.
        """
        from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

        model = "bedrock/global.anthropic.claude-sonnet-4-6"
        deployment_id = "deploy-cache-not-poisoned-1"
        litellm.model_cost[deployment_id] = {"id": deployment_id, "input_cost_per_token": 1e-06}
        obj = LiteLLMLoggingObj(
            model=model,
            messages=[],
            stream=False,
            call_type="aretrieve_batch",
            start_time=time.time(),
            litellm_call_id="cache-not-poisoned",
            function_id="f",
        )
        obj.litellm_params = {"litellm_metadata": {"model_info": {"id": deployment_id}}, "model": model}
        obj.model_call_details["model"] = model
        try:
            cached_before = dict(litellm.get_model_info(model=deployment_id))
            info = obj.get_router_deployment_model_info()
            assert info is not None
            assert dict(litellm.get_model_info(model=deployment_id)) == cached_before
        finally:
            litellm.model_cost.pop(deployment_id, None)

    def test_keeps_declared_rates_when_no_model_is_resolvable(self, logging_obj) -> None:
        """With no model to look a published entry up by, the declared rates stand alone."""
        deployment_id = "deploy-no-model-at-all-1"
        litellm.model_cost[deployment_id] = {
            "id": deployment_id,
            "input_cost_per_token": 9e-06,
            "output_cost_per_token": 2e-05,
            "litellm_provider": "bedrock",
            "mode": "chat",
        }
        logging_obj.litellm_params = {"litellm_metadata": {"model_info": {"id": deployment_id}}}
        logging_obj.model_call_details["model"] = None
        logging_obj.model = None
        try:
            assert logging_obj.get_deployment_model_for_cost() is None
            info = logging_obj.get_router_deployment_model_info()
            assert info is not None
            assert info["input_cost_per_token"] == 9e-06
            assert info["output_cost_per_token"] == 2e-05
        finally:
            litellm.model_cost.pop(deployment_id, None)

    def test_returns_none_when_the_deployment_id_resolves_no_provider(self, logging_obj) -> None:
        """A registration whose id get_model_info cannot resolve yields no pricing."""
        deployment_id = "deploy-unresolvable-provider-1"
        litellm.model_cost[deployment_id] = {"id": deployment_id, "input_cost_per_token": 4e-06}
        logging_obj.litellm_params = {"litellm_metadata": {"model_info": {"id": deployment_id}}}
        logging_obj.model_call_details["model"] = None
        logging_obj.model = None
        try:
            with patch.object(litellm.utils, "get_model_info_for_call", side_effect=Exception("unresolvable")):
                assert logging_obj.get_router_deployment_model_info() is None
        finally:
            litellm.model_cost.pop(deployment_id, None)

    def test_falls_back_to_declared_rates_when_the_model_has_no_published_entry(self, logging_obj) -> None:
        """With no published entry to layer under, the declared rates still apply."""
        deployment_id = "deploy-unpublished-model-1"
        litellm.model_cost[deployment_id] = {"id": deployment_id, "input_cost_per_token": 7e-06}
        logging_obj.litellm_params = {
            "litellm_metadata": {"model_info": {"id": deployment_id}},
            "model": "not-a-real-provider/not-a-real-model-xyz",
        }
        logging_obj.model_call_details["model"] = "not-a-real-provider/not-a-real-model-xyz"
        try:
            info = logging_obj.get_router_deployment_model_info()
            assert info is not None
            assert info["input_cost_per_token"] == 7e-06
        finally:
            litellm.model_cost.pop(deployment_id, None)

    @pytest.mark.parametrize("price_key", ["ocr_add_on_cost_per_page", "ocr_query_fields_cost_per_page"])
    def test_add_on_only_deployment_pricing_counts_as_declared_pricing(self, logging_obj, price_key: str) -> None:
        deployment_id = "deploy-ocr-add-on-only-pricing-1"
        litellm.model_cost[deployment_id] = {
            "id": deployment_id,
            "litellm_provider": "azure_ai",
            "mode": "ocr",
            price_key: 0.5,
        }
        logging_obj.litellm_params = {
            "litellm_metadata": {"model_info": {"id": deployment_id}},
            "model": "azure_ai/doc-intelligence/prebuilt-layout",
        }
        logging_obj.model_call_details["model"] = "azure_ai/doc-intelligence/prebuilt-layout"
        try:
            info = logging_obj.get_router_deployment_model_info()
            assert info is not None
            assert info[price_key] == 0.5
        finally:
            litellm.model_cost.pop(deployment_id, None)

    def test_ocr_only_deployment_pricing_reaches_batch_ocr_cost(self, logging_obj) -> None:
        """Regression: a deployment priced only per page was treated as unpriced, so a retrieved OCR batch
        billed at the published rate while the same deployment's synchronous OCR calls billed at its own."""
        deployment_id = "deploy-ocr-only-pricing-1"
        litellm.model_cost[deployment_id] = {
            "id": deployment_id,
            "litellm_provider": "mistral",
            "mode": "ocr",
            "ocr_cost_per_page": 0.0456,
            "ocr_cost_per_page_batches": 0.0123,
        }
        logging_obj.litellm_params = {
            "litellm_metadata": {"model_info": {"id": deployment_id}},
            "model": "mistral/mistral-ocr-latest",
        }
        logging_obj.model_call_details["model"] = "mistral/mistral-ocr-latest"
        published_annotation_rate = litellm.model_cost["mistral/mistral-ocr-latest"]["annotation_cost_per_page_batches"]
        try:
            info = logging_obj.get_router_deployment_model_info()
            assert info is not None
            assert info["ocr_cost_per_page_batches"] == 0.0123
            pages_only = OCRUsageInfo(pages_processed=3)
            assert ocr_batch_cost("mistral-ocr-latest", "mistral", pages_only, info)[0] == pytest.approx(3 * 0.0123)
            with_annotations = OCRUsageInfo(pages_processed=3, pages_processed_annotation=2)
            assert ocr_batch_cost("mistral-ocr-latest", "mistral", with_annotations, info)[0] == pytest.approx(
                3 * 0.0123 + 2 * published_annotation_rate
            )
        finally:
            litellm.model_cost.pop(deployment_id, None)


class TestRetrieveBatchCostPassesModelIdentity:
    """Regression: retrieving a batch priced it with no model identity at all.

    _handle_completed_batch was called without model_name or model_info, so a
    bedrock batch fell back to the provider's own response model (unresolvable
    under custom_llm_provider="bedrock") and silently cost $0, and a deployment's
    configured rates were ignored entirely.
    """

    @pytest.mark.asyncio
    async def test_forwards_deployment_model_and_pricing(self, monkeypatch) -> None:
        from litellm.litellm_core_utils import litellm_logging as logging_module
        from litellm.types.utils import LiteLLMBatch, Usage

        deployment_id = "deploy-batch-pricing-1"
        litellm.model_cost[deployment_id] = {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "litellm_provider": "bedrock",
            "mode": "chat",
        }

        captured: dict[str, object] = {}

        from litellm.batches.batch_utils import BatchCostUsageResult

        async def fake_handle_completed_batch(**kwargs: object) -> BatchCostUsageResult:
            captured.update(kwargs)
            return BatchCostUsageResult(
                cost=1.25,
                usage=Usage(prompt_tokens=1800, completion_tokens=1000, total_tokens=2800),
                models=["m"],
                successful_requests=1,
                failed_requests=0,
            )

        monkeypatch.setattr(logging_module, "handle_completed_batch", fake_handle_completed_batch)

        obj = LitellmLogging(
            model="bedrock/global.anthropic.claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hey"}],
            stream=False,
            call_type="aretrieve_batch",
            start_time=time.time(),
            litellm_call_id="batch-call-1",
            function_id="f",
        )
        obj.custom_llm_provider = "bedrock"
        obj.litellm_params = {"litellm_metadata": {"model_info": {"id": deployment_id}}}

        batch = LiteLLMBatch(
            id="batch_abc",
            completion_window="24h",
            created_at=1,
            endpoint="/v1/chat/completions",
            input_file_id="file-in",
            object="batch",
            status="completed",
            output_file_id="file-out",
        )

        try:
            with contextlib.suppress(Exception):
                await obj._async_success_handler_body(result=batch, start_time=None, end_time=None)
        finally:
            litellm.model_cost.pop(deployment_id, None)

        assert captured, "handle_completed_batch was never called"
        assert captured["model_name"] == "bedrock/global.anthropic.claude-sonnet-4-6"
        assert captured["model_info"] is not None
        assert captured["model_info"]["input_cost_per_token"] == 0.0

    @pytest.mark.asyncio
    async def test_forwards_vertex_location_of_the_deployment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.litellm_core_utils import litellm_logging as logging_module

        captured: dict[str, object] = {}

        from litellm.batches.batch_utils import BatchCostUsageResult
        from litellm.types.utils import LiteLLMBatch, Usage

        async def fake_handle_completed_batch(**kwargs: object) -> BatchCostUsageResult:
            captured.update(kwargs)
            return BatchCostUsageResult(
                cost=1.25,
                usage=Usage(prompt_tokens=1800, completion_tokens=1000, total_tokens=2800),
                models=["gemini-3.5-flash"],
                successful_requests=1,
                failed_requests=0,
            )

        monkeypatch.setattr(logging_module, "handle_completed_batch", fake_handle_completed_batch)

        obj = LitellmLogging(
            model="vertex_ai/gemini-3.5-flash",
            messages=[{"role": "user", "content": "Hey"}],
            stream=False,
            call_type="aretrieve_batch",
            start_time=time.time(),
            litellm_call_id="batch-call-2",
            function_id="f",
        )
        obj.custom_llm_provider = "vertex_ai"
        obj.litellm_params = {"vertex_project": "proj-1", "vertex_location": "us-central1"}

        batch = LiteLLMBatch(
            id="batch_vertex",
            completion_window="24h",
            created_at=1,
            endpoint="/v1/chat/completions",
            input_file_id="file-in",
            object="batch",
            status="completed",
            output_file_id="file-out",
        )

        with contextlib.suppress(Exception):
            await obj._async_success_handler_body(result=batch, start_time=None, end_time=None)

        assert captured, "handle_completed_batch was never called"
        assert captured["vertex_location"] == "us-central1"


class TestRetrieveBatchPricesOnlyFinalBatches:
    """Regression (LIT-7048): retrieving a provider-id batch priced it on every poll.

    Every retrieve of one batch logs under the same spend row, so pricing a poll
    that landed before the output existed wrote that row at $0 and pinned it there.
    Only a final batch gets priced; an in-flight poll carries no cost at all.
    """

    @staticmethod
    def _logging_obj() -> LitellmLogging:
        obj = LitellmLogging(
            model="gpt-5.6-luna",
            messages=[{"role": "user", "content": "Hey"}],
            stream=False,
            call_type="aretrieve_batch",
            start_time=time.time(),
            litellm_call_id="batch-call-2",
            function_id="f",
        )
        obj.update_environment_variables(
            model="gpt-5.6-luna", user=None, optional_params={}, litellm_params={}, custom_llm_provider="openai"
        )
        return obj

    @staticmethod
    def _batch(status: str, output_file_id: str | None):
        from litellm.types.utils import LiteLLMBatch

        return LiteLLMBatch.model_validate(
            {
                "id": "batch_6a9c99e185588190877d391f8b9d7f8a",
                "completion_window": "24h",
                "created_at": 1,
                "endpoint": "/v1/chat/completions",
                "input_file_id": "file-in",
                "object": "batch",
                "status": "validating",
                "output_file_id": output_file_id,
                "usage": {
                    "input_tokens": 29,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 48,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 77,
                },
            }
        ).model_copy(update={"status": status})

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "output_file_id"),
        [("validating", None), ("in_progress", None), ("finalizing", None), ("completed", None), ("complete", None)],
    )
    async def test_non_final_batch_is_not_priced(self, monkeypatch, status, output_file_id) -> None:
        from litellm.litellm_core_utils import litellm_logging as logging_module

        handle_completed_batch = AsyncMock()
        monkeypatch.setattr(logging_module, "handle_completed_batch", handle_completed_batch)
        batch = self._batch(status, output_file_id)
        logging_obj = self._logging_obj()

        await logging_obj._async_success_handler_body(result=batch, start_time=None, end_time=None)

        handle_completed_batch.assert_not_awaited()
        assert logging_obj.model_call_details["response_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_completed_batch_with_output_is_priced(self, monkeypatch) -> None:
        from litellm.batches.batch_utils import BatchCostUsageResult
        from litellm.litellm_core_utils import litellm_logging as logging_module
        from litellm.types.utils import Usage

        handle_completed_batch = AsyncMock(
            return_value=BatchCostUsageResult(
                cost=8e-06,
                usage=Usage(prompt_tokens=26, completion_tokens=9, total_tokens=35),
                models=["gpt-5.6-luna"],
                successful_requests=2,
                failed_requests=0,
            )
        )
        monkeypatch.setattr(logging_module, "handle_completed_batch", handle_completed_batch)
        batch = self._batch("completed", "file-out")

        await self._logging_obj()._async_success_handler_body(result=batch, start_time=None, end_time=None)

        handle_completed_batch.assert_awaited_once()
        assert batch._hidden_params["response_cost"] == 8e-06
        assert batch.usage is not None
        assert batch.usage.total_tokens == 35

    @pytest.mark.parametrize("batch_ignore_default_logging", [True, False])
    def test_sync_logger_gets_a_free_event_for_the_cost_poller_retrieve(
        self, batch_ignore_default_logging: bool
    ) -> None:
        sync_events: list[object] = []

        class SyncOnlyLogger(CustomLogger):
            def log_success_event(
                self,
                kwargs: dict[str, object],
                response_obj: object,
                start_time: dt_object,
                end_time: dt_object,
            ) -> None:
                sync_events.append(kwargs["response_cost"])

        logging_obj = LitellmLogging(
            model="gpt-5.6-luna",
            messages=[{"role": "user", "content": "Hey"}],
            stream=False,
            call_type="aretrieve_batch",
            start_time=time.time(),
            litellm_call_id="batch-call-3",
            function_id="f",
            dynamic_success_callbacks=[SyncOnlyLogger()],
        )
        logging_obj.update_environment_variables(
            model="gpt-5.6-luna",
            user=None,
            optional_params={},
            litellm_params={"litellm_metadata": {"batch_ignore_default_logging": batch_ignore_default_logging}},
            custom_llm_provider="openai",
        )

        logging_obj.success_handler(
            result=self._batch("completed", "file-out"),
            start_time=dt_object.now(),
            end_time=dt_object.now(),
            for_async_request=True,
        )

        assert len(sync_events) == 1
        assert isinstance(sync_events[0], float)
        assert (sync_events[0] == 0.0) is batch_ignore_default_logging

    def test_logged_usage_object_keeps_the_batch_chat_usage(self) -> None:
        from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload
        from litellm.types.utils import Usage

        aggregate: Final = Usage(
            prompt_tokens=29, completion_tokens=48, total_tokens=77, reasoning_tokens=3, cache_creation_input_tokens=300
        )
        billed: Final = self._batch("completed", "file-out").model_copy(update={"usage": aggregate})
        provider_read: Final = self._batch("completed", "file-out")
        now: Final = dt_object(2026, 1, 1, 12, 0, 0)

        usage_objects: Final = tuple(
            payload["metadata"]["usage_object"]
            for payload in (
                get_standard_logging_object_payload(
                    kwargs={"litellm_params": {}},
                    init_response_obj=batch,
                    start_time=now,
                    end_time=now,
                    logging_obj=self._logging_obj(),
                    status="success",
                )
                for batch in (billed, provider_read)
            )
            if payload is not None
        )

        assert usage_objects[0] == aggregate.model_dump()
        assert usage_objects[1]["prompt_tokens"] == 29
        assert "input_tokens" not in usage_objects[1]


class TestAnthropicPassthroughCustomPricing:
    """Verify the Anthropic pass-through handler forwards custom pricing."""

    def test_completion_cost_receives_custom_pricing_args(self):
        """_create_anthropic_response_logging_payload should pass
        custom_pricing and router_model_id to litellm.completion_cost
        when the logging object carries custom pricing in model_info."""
        from unittest.mock import patch

        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )
        from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
            AnthropicPassthroughLoggingHandler,
        )

        logging_obj = LiteLLMLoggingObj(
            model="claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "Hi"}],
            stream=False,
            call_type="anthropic_messages",
            start_time=time.time(),
            litellm_call_id="test-456",
            function_id="test-fn",
        )
        logging_obj.update_environment_variables(
            model="claude-sonnet-4-20250514",
            user="",
            optional_params={},
            litellm_params={
                "api_base": "",
                "litellm_metadata": {
                    "model_info": {
                        "id": "claude-custom-pricing",
                        "input_cost_per_token": 0.5,
                        "output_cost_per_token": 1.5,
                    },
                },
            },
        )
        logging_obj.model_call_details["custom_llm_provider"] = "anthropic"

        mock_response = ModelResponse()
        mock_response.usage = {"prompt_tokens": 10, "completion_tokens": 5}  # type: ignore

        with patch("litellm.completion_cost", return_value=42.0) as mock_cost:
            AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
                litellm_model_response=mock_response,
                model="claude-sonnet-4-20250514",
                kwargs={},
                start_time=time.time(),
                end_time=time.time(),
                logging_obj=logging_obj,
            )

            mock_cost.assert_called_once()
            call_kwargs = mock_cost.call_args
            assert call_kwargs.kwargs.get("custom_pricing") is True
            assert call_kwargs.kwargs.get("router_model_id") == "claude-custom-pricing"


class TestUpdateFromKwargs:
    """Tests for the update_from_kwargs convenience wrapper."""

    def test_extracts_metadata_from_kwargs(self, logging_obj):
        metadata = {"user_api_key": "sk-test", "model_info": {"id": "abc"}}
        kwargs = {"metadata": metadata, "other_key": "ignored"}

        logging_obj.update_from_kwargs(
            kwargs=kwargs,
            litellm_params={"litellm_call_id": "call-1"},
        )

        assert logging_obj.litellm_params["metadata"] == metadata
        assert logging_obj.litellm_params["litellm_call_id"] == "call-1"

    def test_extracts_litellm_metadata_from_kwargs(self, logging_obj):
        lm_meta = {
            "model_info": {
                "id": "deploy-1",
                "input_cost_per_token": 0.001,
                "output_cost_per_token": 0.002,
            }
        }
        kwargs = {"litellm_metadata": lm_meta}

        logging_obj.update_from_kwargs(
            kwargs=kwargs,
            litellm_params={"litellm_call_id": "call-2"},
        )

        assert logging_obj.litellm_params["litellm_metadata"] == lm_meta
        assert logging_obj.litellm_params["litellm_call_id"] == "call-2"

    def test_backfills_metadata_from_litellm_metadata(self, logging_obj):
        """When only litellm_metadata is present, metadata should be backfilled."""
        lm_meta = {"model_info": {"id": "deploy-1"}}
        kwargs = {"litellm_metadata": lm_meta}

        logging_obj.update_from_kwargs(kwargs=kwargs)

        assert logging_obj.litellm_params["metadata"] == lm_meta

    def test_no_backfill_when_metadata_already_present(self, logging_obj):
        metadata = {"user_api_key": "sk-real"}
        lm_meta = {"model_info": {"id": "deploy-1"}}
        kwargs = {"metadata": metadata, "litellm_metadata": lm_meta}

        logging_obj.update_from_kwargs(kwargs=kwargs)

        assert logging_obj.litellm_params["metadata"] == metadata
        assert logging_obj.litellm_params["litellm_metadata"] == lm_meta

    def test_caller_litellm_params_win_over_kwargs(self, logging_obj):
        """Explicit litellm_params metadata merges into kwargs metadata without overwriting."""
        kwargs = {"metadata": {"from_kwargs": True}}

        logging_obj.update_from_kwargs(
            kwargs=kwargs,
            litellm_params={"metadata": {"from_caller": True}, "litellm_call_id": "x"},
        )

        # kwargs metadata is preserved, caller metadata is merged in
        assert logging_obj.litellm_params["metadata"] == {
            "from_kwargs": True,
            "from_caller": True,
        }

    def test_kwargs_metadata_wins_over_caller_metadata_in_conflict(self, logging_obj):
        """kwargs metadata takes precedence; caller litellm_params metadata is merged without overwriting."""
        kwargs = {"metadata": {"from_kwargs": True, "shared_key": "kwargs_value"}}

        logging_obj.update_from_kwargs(
            kwargs=kwargs,
            litellm_params={
                "metadata": {"from_caller": True, "shared_key": "caller_value"},
                "litellm_call_id": "x",
            },
        )

        # kwargs metadata is preserved (shared_key keeps the kwargs value), caller-only keys are added
        assert logging_obj.litellm_params["metadata"] == {
            "from_kwargs": True,
            "from_caller": True,
            "shared_key": "kwargs_value",  # kwargs wins on conflict
        }

    def test_custom_pricing_detected_via_litellm_metadata(self, logging_obj):
        """Custom pricing in litellm_metadata.model_info should set custom_pricing flag."""
        from litellm.litellm_core_utils.litellm_logging import (
            use_custom_pricing_for_model,
        )

        lm_meta = {
            "model_info": {
                "id": "deploy-custom",
                "input_cost_per_token": 0.005,
                "output_cost_per_token": 0.015,
            }
        }
        kwargs = {"litellm_metadata": lm_meta}

        logging_obj.update_from_kwargs(kwargs=kwargs)

        assert use_custom_pricing_for_model(logging_obj.litellm_params) is True

    def test_additional_params_forwarded(self, logging_obj):
        kwargs = {"metadata": {}}
        logging_obj.update_from_kwargs(
            kwargs=kwargs,
            model="gpt-5",
            user="test-user",
            optional_params={"temperature": 0.7},
            custom_llm_provider="openai",
        )

        assert logging_obj.model == "gpt-5"
        assert logging_obj.user == "test-user"
        assert logging_obj.model_call_details["custom_llm_provider"] == "openai"

    def test_empty_kwargs_no_error(self, logging_obj):
        logging_obj.update_from_kwargs(
            kwargs={},
            litellm_params={"litellm_call_id": "call-empty"},
        )
        assert logging_obj.litellm_params["litellm_call_id"] == "call-empty"

    @pytest.mark.parametrize("caller_metadata", [None, "not-a-dict", 42])
    def test_non_dict_caller_metadata_does_not_break_the_merge(self, logging_obj, caller_metadata):
        logging_obj.update_from_kwargs(
            kwargs={"metadata": caller_metadata, "litellm_metadata": {"user_api_key_hash": "hashed"}},
            litellm_params={"metadata": {"user_api_key_hash": "hashed", "litellm_api_version": "1.0"}},
        )

        assert logging_obj.litellm_params["metadata"]["user_api_key_hash"] == "hashed"

    def test_does_not_mutate_caller_metadata_dict(self, logging_obj):
        caller_metadata: dict = {}

        logging_obj.update_from_kwargs(
            kwargs={"metadata": caller_metadata, "litellm_metadata": {"user_api_key_hash": "hashed"}},
            litellm_params={"metadata": {"user_api_key_hash": "hashed", "litellm_api_version": "1.0"}},
        )

        assert caller_metadata == {}
        assert logging_obj.litellm_params["metadata"]["user_api_key_hash"] == "hashed"


def test_logging_prevent_double_logging(logging_obj):
    """
    When using a bridge, log only once from the underlying bridge call.
    This is to avoid double logging.
    """
    logging_obj.stream = False
    logging_obj.mark_logging_complete(event_type="sync_success")
    assert logging_obj.should_run_logging(event_type="sync_success") is False
    assert logging_obj.should_run_logging(event_type="sync_failure") is True
    assert logging_obj.should_run_logging(event_type="async_success") is True
    assert logging_obj.should_run_logging(event_type="async_failure") is True


class _FailureCountingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.async_failure_events: asyncio.Queue[None] = asyncio.Queue()
        self.sync_failure_events: asyncio.Queue[None] = asyncio.Queue()

    async def async_log_failure_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self.async_failure_events.put_nowait(None)

    def log_failure_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self.sync_failure_events.put_nowait(None)


def _register_failure_counting_logger(
    monkeypatch: pytest.MonkeyPatch,
    logger: _FailureCountingLogger,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [logger])
    monkeypatch.setattr(litellm, "_async_failure_callback", [logger])


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", (False, True))
@pytest.mark.parametrize("callback_raises", (False, True))
@pytest.mark.parametrize("guardrail_scope", (False, True))
async def test_failure_callbacks_release_exception_without_losing_traceback(
    logging_obj: LitellmLogging,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sync: bool,
    callback_raises: bool,
    guardrail_scope: bool,
) -> None:
    caplog.set_level(logging.CRITICAL, logger="LiteLLM")

    class Body(str):
        pass

    class Failure(Exception):
        pass

    observations: Final[asyncio.Queue[tuple[bool, bool, bool, bool]]] = asyncio.Queue()
    references: Final[asyncio.Queue[weakref.ReferenceType[Body]]] = asyncio.Queue()

    class Recorder(CustomLogger):
        def record(self, kwargs: dict[str, object]) -> None:
            failure: Final = kwargs.get("exception")
            trace: Final = kwargs.get("traceback_exception")
            scoped: Final = (
                logging_obj.guardrail_scoped_copy() if guardrail_scope else logging_obj.attempt_scoped_copy()
            )
            scoped.dynamic_failure_callbacks = []
            scoped.failure_handler(cast(Exception, failure), cast(str, trace))
            observations.put_nowait(
                (
                    isinstance(failure, Failure),
                    isinstance(failure, BaseException)
                    and "failed_request" in "".join(traceback.format_exception(failure)),
                    isinstance(trace, str) and "Failure: upstream failure" in trace,
                    "exception" not in scoped.model_call_details and kwargs.get("exception") is failure,
                )
            )
            if callback_raises:
                raise RuntimeError("callback failed")

        def log_failure_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            self.record(kwargs)

        async def async_log_failure_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            self.record(kwargs)

    recorder: Final = Recorder()
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [])
    logging_obj.call_type = "completion" if sync else "acompletion"
    logging_obj.dynamic_failure_callbacks = [recorder]
    logging_obj.dynamic_async_failure_callbacks = [recorder]

    async def failed_request() -> None:
        body: Final = Body("x" * 1024**2)
        references.put_nowait(weakref.ref(body))
        try:
            raise Failure("upstream failure")
        except Failure as error:
            if sync:
                logging_obj.failure_handler(error, traceback.format_exc())
            else:
                await logging_obj.async_failure_handler(error, traceback.format_exc())
            raise

    gc.disable()
    try:
        with pytest.raises(Failure, match="upstream failure"):
            await failed_request()
        caplog.clear()
        assert observations.qsize() == 1
        assert observations.get_nowait() == (True, True, True, True)
        assert references.get_nowait()() is None
    finally:
        gc.enable()


@pytest.mark.asyncio
async def test_retry_failure_callbacks_keep_estimates_and_no_log_filtering_when_a_callback_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observations: Final[asyncio.Queue[tuple[str, bool, bool, bool]]] = asyncio.Queue()
    error: Final = litellm.ServiceUnavailableError("upstream failure", model="test-model", llm_provider="openai")

    class Recorder(CustomLogger):
        logs_every_failed_attempt = True
        wants_failed_prompt_token_estimate = True
        runs_on_no_log_requests = True

        def __init__(self, label: str, raises: bool) -> None:
            super().__init__()
            self.label = label
            self.raises = raises

        async def async_log_failure_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            observations.put_nowait(
                (
                    self.label,
                    kwargs.get("exception") is error,
                    kwargs.get("traceback_exception") == "upstream traceback",
                    isinstance(kwargs.get(FAILED_PROMPT_TOKEN_ESTIMATE_KEY), int),
                )
            )
            if self.raises:
                raise RuntimeError("callback failed")

    filtered: Final = _EveryFailureAttemptRecorder()
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "global_disable_no_log_param", False)
    logging_obj: Final = LitellmLogging(
        model="hosted_vllm/test-model",
        messages=[{"role": "user", "content": "count these prompt words"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="failed-retry",
        function_id="fn",
        dynamic_async_failure_callbacks=[Recorder("broken", True), Recorder("healthy", False), filtered],
    )
    logging_obj.update_environment_variables(
        model="hosted_vllm/test-model", user="", optional_params={}, litellm_params={"no-log": True}
    )
    for index in range(2):
        marker: Final = datetime.datetime(2026, 1, 1) + datetime.timedelta(seconds=index)
        logging_obj.model_call_details["current_attempt_api_call_start_time"] = marker
        await logging_obj.async_failure_handler(error, "upstream traceback", marker, marker)

    assert tuple(observations.get_nowait() for _ in range(observations.qsize())) == (
        ("broken", True, True, True),
        ("healthy", True, True, True),
        ("broken", True, True, True),
        ("healthy", True, True, True),
    )
    assert filtered.payloads == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "event",
    ["async_success", "sync_success", "async_failure", "sync_failure"],
)
def test_mark_logging_complete_flags_by_stream_and_event(
    logging_obj: LitellmLogging,
    stream: bool,
    event: Literal["async_success", "sync_success", "async_failure", "sync_failure"],
) -> None:
    events: Final[tuple[Literal["async_success", "sync_success", "async_failure", "sync_failure"], ...]] = (
        "async_success",
        "sync_success",
        "async_failure",
        "sync_failure",
    )
    attempt_marker: Final = datetime_unit_test(2026, 1, 1)
    logging_obj.stream = stream
    logging_obj.model_call_details["current_attempt_api_call_start_time"] = attempt_marker

    logging_obj.mark_logging_complete(event_type=event)

    expected_to_run: Final = stream and event in ("async_success", "sync_success")
    assert logging_obj.should_run_logging(event_type=event) is expected_to_run
    assert all(logging_obj.should_run_logging(event_type=other_event) for other_event in events if other_event != event)
    if event == "async_failure":
        assert logging_obj.model_call_details["async_failure_logged_attempt"] is attempt_marker
    else:
        assert "async_failure_logged_attempt" not in logging_obj.model_call_details


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("concurrent", [False, True])
async def test_async_failure_handler_dispatches_once_on_repeated_notifications(
    logging_obj: LitellmLogging,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    concurrent: bool,
) -> None:
    failure_logger: Final = _FailureCountingLogger()
    _register_failure_counting_logger(monkeypatch, failure_logger)
    logging_obj.stream = stream
    logging_obj.model_call_details["litellm_params"] = {}
    error: Final = litellm.ServiceUnavailableError("503", "anthropic", "claude")
    failure_calls: Final = tuple(logging_obj.async_failure_handler(error, "tb") for _ in range(3))

    if concurrent:
        await asyncio.gather(*failure_calls)
    else:
        for failure_call in failure_calls:
            await failure_call

    assert failure_logger.async_failure_events.qsize() == 1


def test_sync_failure_handler_dispatches_once_on_repeated_streaming_notifications(
    logging_obj: LitellmLogging,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure_logger: Final = _FailureCountingLogger()
    _register_failure_counting_logger(monkeypatch, failure_logger)
    logging_obj.stream = True
    logging_obj.call_type = "completion"
    logging_obj.model_call_details["litellm_params"] = {}
    error: Final = litellm.ServiceUnavailableError("503", "anthropic", "claude")

    for _ in range(3):
        logging_obj.failure_handler(error, "tb")

    assert failure_logger.sync_failure_events.qsize() == 1


@pytest.mark.asyncio
async def test_streaming_sync_and_async_failure_dedupe_independently(
    logging_obj: LitellmLogging,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure_logger: Final = _FailureCountingLogger()
    _register_failure_counting_logger(monkeypatch, failure_logger)
    logging_obj.stream = True
    logging_obj.call_type = "completion"
    logging_obj.model_call_details["litellm_params"] = {}
    error: Final = litellm.ServiceUnavailableError("503", "anthropic", "claude")

    await logging_obj.async_failure_handler(error, "tb")
    await logging_obj.async_failure_handler(error, "tb")
    logging_obj.failure_handler(error, "tb")
    logging_obj.failure_handler(error, "tb")

    assert failure_logger.async_failure_events.qsize() == 1
    assert failure_logger.sync_failure_events.qsize() == 1


def test_streaming_success_is_not_marked_complete(logging_obj: LitellmLogging) -> None:
    logging_obj.stream = True

    logging_obj.mark_logging_complete(event_type="async_success")
    logging_obj.mark_logging_complete(event_type="sync_success")

    assert logging_obj.should_run_logging(event_type="async_success") is True
    assert logging_obj.should_run_logging(event_type="sync_success") is True
    assert "has_logged_async_success" not in logging_obj.model_call_details
    assert "has_logged_sync_success" not in logging_obj.model_call_details


@pytest.mark.asyncio
async def test_datadog_logger_not_shadowed_by_llm_obs(monkeypatch):
    """Ensure DataDog logger instantiates even when LLM Obs logger already cached."""

    # Ensure required env vars exist for Datadog loggers
    monkeypatch.setenv("DD_API_KEY", "test")
    monkeypatch.setenv("DD_SITE", "us5.datadoghq.com")

    from litellm.integrations.datadog.datadog import DataDogLogger
    from litellm.integrations.datadog.datadog_llm_obs import DataDogLLMObsLogger
    from litellm.litellm_core_utils import litellm_logging as logging_module

    logging_module._in_memory_loggers.clear()

    try:
        # Cache an LLM Obs logger first to mirror callbacks=["datadog_llm_observability", ...]
        obs_logger = DataDogLLMObsLogger()
        logging_module._in_memory_loggers.append(obs_logger)

        datadog_logger = logging_module._init_custom_logger_compatible_class(
            logging_integration="datadog",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )

        # Regression check: we expect a distinct DataDogLogger, not the LLM Obs logger
        assert type(datadog_logger) is DataDogLogger
        assert any(isinstance(cb, DataDogLLMObsLogger) for cb in logging_module._in_memory_loggers)
        assert any(type(cb) is DataDogLogger for cb in logging_module._in_memory_loggers)
    finally:
        logging_module._in_memory_loggers.clear()


@pytest.mark.asyncio
async def test_logfire_logger_accepts_env_vars_for_base_url(monkeypatch):
    """Ensure Logfire logger uses LOGFIRE_BASE_URL to build the OTLP HTTP endpoint (/v1/traces)."""

    # Required env vars for Logfire integration
    monkeypatch.setenv("LOGFIRE_TOKEN", "test-token")
    monkeypatch.setenv("LOGFIRE_BASE_URL", "https://logfire-api-custom.pydantic.dev")  # no trailing slash on purpose

    # Import after env vars are set (important if module-level caching exists)
    from litellm.integrations.opentelemetry import OpenTelemetry  # logger class
    from litellm.litellm_core_utils import litellm_logging as logging_module

    logging_module._in_memory_loggers.clear()

    try:
        # Instantiate via the same mechanism LiteLLM uses for callbacks=["logfire"]
        logger = logging_module._init_custom_logger_compatible_class(
            logging_integration="logfire",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )

        # Sanity: we got the right logger type and it is cached
        assert type(logger) is OpenTelemetry
        assert any(type(cb) is OpenTelemetry for cb in logging_module._in_memory_loggers)

        # Core regression check: base URL env var should influence the exporter endpoint.
        #
        # OpenTelemetry integration has historically stored config on the instance.
        # We defensively check a few common attribute names to avoid brittle coupling.
        cfg = (
            getattr(logger, "otel_config", None)
            or getattr(logger, "config", None)
            or getattr(logger, "_otel_config", None)
        )
        assert cfg is not None, "Expected OpenTelemetry logger to keep an otel config on the instance"

        endpoint = getattr(cfg, "endpoint", None) or getattr(cfg, "otlp_endpoint", None)
        assert endpoint is not None, "Expected otel config to expose the OTLP endpoint"

        assert endpoint == "https://logfire-api-custom.pydantic.dev/v1/traces"

    finally:
        logging_module._in_memory_loggers.clear()


@pytest.mark.parametrize(
    ("api_host", "expected_endpoint"),
    [
        (None, "https://app.langtrace.ai/api/trace"),
        ("http://langtrace.internal:3000/", "http://langtrace.internal:3000/api/trace"),
        ("http://langtrace.internal:3000/api/trace", "http://langtrace.internal:3000/api/trace"),
    ],
)
def test_langtrace_callback_exports_to_api_trace_with_x_api_key(
    monkeypatch: pytest.MonkeyPatch, api_host: str | None, expected_endpoint: str
) -> None:
    """The exporter must post to Langtrace's complete /api/trace path with the key in x-api-key,
    without leaking it into the process-wide OTEL_EXPORTER_OTLP_TRACES_HEADERS."""
    import requests_mock
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import SpanExportResult

    from litellm.integrations.opentelemetry import OpenTelemetry
    from litellm.litellm_core_utils import litellm_logging as logging_module

    api_key: Final = "synthetic-langtrace-key"
    monkeypatch.setenv("LANGTRACE_API_KEY", api_key)
    monkeypatch.delenv("LANGTRACE_API_HOST", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", raising=False)
    if api_host is not None:
        monkeypatch.setenv("LANGTRACE_API_HOST", api_host)
    logging_module._in_memory_loggers.clear()
    try:
        logger: Final = logging_module._init_custom_logger_compatible_class(
            logging_integration="langtrace",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        assert type(logger) is OpenTelemetry and logger.callback_name == "langtrace"
        exporter: Final = logger._get_span_processor().span_exporter
        assert isinstance(exporter, OTLPSpanExporter)
        with requests_mock.Mocker() as collector:
            collector.post(expected_endpoint, status_code=200)
            assert exporter.export(()) is SpanExportResult.SUCCESS
        assert [(request.url, request.headers.get("x-api-key")) for request in collector.request_history] == [
            (expected_endpoint, api_key)
        ]
        assert "OTEL_EXPORTER_OTLP_TRACES_HEADERS" not in os.environ
    finally:
        logging_module._in_memory_loggers.clear()


@pytest.mark.asyncio
async def test_logging_result_for_bridge_calls(logging_obj):
    """
    When using a bridge, log only once from the underlying bridge call.
    This is to avoid double logging.
    """
    import asyncio

    import litellm

    with patch.object(
        litellm.litellm_core_utils.litellm_logging,
        "get_standard_logging_object_payload",
    ) as mock_should_run_logging:
        await litellm.anthropic_messages(
            max_tokens=100,
            messages=[{"role": "user", "content": "Hey"}],
            model="openai/codex-mini-latest",
            mock_response="Hello, world!",
        )
        await asyncio.sleep(1)
        assert mock_should_run_logging.call_count == 1


@pytest.mark.asyncio
async def test_anthropic_messages_marks_litellm_params_async():
    """LIT-4447: the async ``anthropic_messages`` entrypoint must plant
    ``aanthropic_messages`` in ``litellm_params`` so ``_is_sync_litellm_request``
    classifies the request async and the sync CustomLogger hook does not fire in
    addition to the async one, mirroring how ``acompletion`` / ``aresponses`` set
    their own async markers."""
    import asyncio

    import litellm
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.llms.anthropic.messages.native import handler as python_messages

    captured = {}
    logged = asyncio.Event()

    class CaptureLogger(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            captured["litellm_params"] = kwargs.get("litellm_params", {})
            logged.set()

    logger = CaptureLogger()
    logger.log_success_event = MagicMock()
    original_callbacks = getattr(litellm, "callbacks", [])
    try:
        litellm.callbacks = [logger]
        await python_messages.anthropic_messages(
            max_tokens=100,
            messages=[{"role": "user", "content": "Hey"}],
            model="anthropic/claude-sonnet-4-5",
            mock_response="Hello, world!",
        )
        await asyncio.wait_for(logged.wait(), timeout=10)

        assert captured["litellm_params"].get("aanthropic_messages") is True
        assert LitellmLogging.is_sync_litellm_request(captured["litellm_params"]) is False
        logger.log_success_event.assert_not_called()
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_arealtime_marks_litellm_params_async(monkeypatch):
    """LIT-6973: ``_arealtime`` must plant ``_arealtime`` in ``litellm_params`` so
    ``_is_sync_litellm_request`` classifies the session async and a failed session
    reaches a CustomLogger's failure hook once, through the async path only, even
    though the sync ``failure_handler`` still runs ahead of the async one."""
    captured = {}
    async_logged = asyncio.Event()

    class CaptureLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            captured["litellm_params"] = kwargs.get("litellm_params", {})
            async_logged.set()

    logger = CaptureLogger()
    logger.log_failure_event = MagicMock()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    with pytest.raises(ValueError, match="Unsupported model"):
        await litellm._arealtime(model="anthropic/claude-x", websocket=MagicMock())
    await asyncio.wait_for(async_logged.wait(), timeout=10)
    logger.log_failure_event.assert_not_called()
    assert captured["litellm_params"].get("_arealtime") is True
    assert LitellmLogging.is_sync_litellm_request(captured["litellm_params"]) is False


@pytest.mark.asyncio
async def test_aresponses_websocket_turn_reaches_a_custom_logger_through_the_async_hook_only(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.litellm_core_utils import thread_pool_executor
    from litellm.responses.main import base_llm_http_handler

    class InlineExecutor:
        def submit(self, fn, *args, **kwargs):
            fn(*args, **kwargs)

    sessions: list[LitellmLogging] = []

    async def open_session(**kwargs):
        sessions.append(kwargs["logging_obj"])

    async_logged = asyncio.Event()
    sync_call_ids: list[str] = []
    async_call_ids: list[str] = []

    class CaptureLogger(CustomLogger):
        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            sync_call_ids.append(kwargs["litellm_call_id"])

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            async_call_ids.append(kwargs["litellm_call_id"])
            async_logged.set()

    logger = CaptureLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    monkeypatch.setattr(litellm, "success_callback", ["cache", logger])
    monkeypatch.setattr(litellm, "_async_success_callback", [logger])
    monkeypatch.setattr(thread_pool_executor, "executor", InlineExecutor())
    with patch.object(  # test-quality-ok: the provider socket is the seam; how a turn of the session logs is under test
        base_llm_http_handler, "async_responses_websocket", AsyncMock(side_effect=open_session)
    ):
        await litellm._aresponses_websocket(model="openai/gpt-4o", websocket=MagicMock(), api_key="sk-test")
    turn = sessions[0].copy_for_new_call("ws-turn-2", dt_object.now())

    await turn.dispatch_success_handlers(
        litellm.ResponsesAPIResponse(
            id="resp_turn_2", created_at=0, output=[], parallel_tool_calls=False, tool_choice="auto", tools=[]
        ),
        prefer_async_handlers=True,
    )
    await asyncio.wait_for(async_logged.wait(), timeout=10)

    assert (async_call_ids, sync_call_ids) == (["ws-turn-2"], [])


@pytest.mark.asyncio
async def test_aresponses_websocket_hands_back_the_provider_failure_without_a_success_log(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.responses.main import base_llm_http_handler

    success_events = []

    class CaptureLogger(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            success_events.append(response_obj)

    monkeypatch.setattr(litellm, "callbacks", [CaptureLogger()])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    failure = litellm.BadRequestError(message="invalid_encrypted_content", model="gpt-4o", llm_provider="openai")
    with patch.object(  # test-quality-ok: the provider socket is the seam; how the wrapper treats the relay's outcome is under test
        base_llm_http_handler, "async_responses_websocket", AsyncMock(return_value=failure)
    ):
        outcome = await litellm._aresponses_websocket(model="openai/gpt-4o", websocket=MagicMock(), api_key="sk-test")
    await asyncio.sleep(0)
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10.0)

    assert outcome is failure
    assert success_events == []


@pytest.mark.asyncio
async def test_agenerate_content_marks_litellm_params_async():
    """LIT-4475: the async ``agenerate_content`` entrypoint must plant
    ``agenerate_content`` in ``litellm_params`` so ``_is_sync_litellm_request``
    classifies the nested delegated call async, preventing the sync CustomLogger
    hook from firing alongside the async one."""
    import time

    import litellm

    logging_obj = LitellmLogging(
        model="gemini/gemini-2.0-flash",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="agenerate_content",
        start_time=time.time(),
        litellm_call_id="agenerate-content-marker-check",
        function_id="fn",
    )
    try:
        await litellm.agenerate_content(
            model="gemini/gemini-2.0-flash",
            contents=[{"role": "user", "parts": [{"text": "hi"}]}],
            mock_response="hello",
            litellm_logging_obj=logging_obj,
        )
    except Exception:
        pass

    litellm_params = logging_obj.model_call_details.get("litellm_params", {})
    assert litellm_params.get("agenerate_content") is True
    assert LitellmLogging.is_sync_litellm_request(litellm_params) is False


@pytest.mark.asyncio
async def test_logging_non_streaming_request():
    import asyncio

    from litellm.integrations.custom_logger import CustomLogger

    class MockPrometheusLogger(CustomLogger):
        pass

    import litellm

    # Save original callbacks to restore after test
    original_callbacks = getattr(litellm, "callbacks", [])

    try:
        mock_logging_obj = MockPrometheusLogger()

        litellm.callbacks = [mock_logging_obj]

        with patch.object(
            mock_logging_obj,
            "async_log_success_event",
        ) as mock_async_log_success_event:
            await litellm.acompletion(
                max_tokens=100,
                messages=[{"role": "user", "content": "Hey"}],
                model="openai/codex-mini-latest",
                mock_response="Hello, world!",
            )
            await asyncio.sleep(1)

            # Filter calls to only count the one with the expected input message "Hey"
            # Bridge models may make internal calls that also log, so we filter by the actual input
            calls_with_expected_input = []
            for call in mock_async_log_success_event.call_args_list:
                messages = call.kwargs.get("kwargs", {}).get("messages", [])
                if messages and len(messages) > 0:
                    first_message_content = messages[0].get("content")
                    if first_message_content == "Hey":
                        calls_with_expected_input.append(call)

            # Assert that we have exactly one call with the expected input
            assert len(calls_with_expected_input) == 1, (
                f"Expected 1 call with input 'Hey', but got {len(calls_with_expected_input)}. "
                f"Total calls: {mock_async_log_success_event.call_count}"
            )

            # Use the filtered call for assertions
            call_args = calls_with_expected_input[0]
            standard_logging_object = call_args.kwargs["kwargs"]["standard_logging_object"]
            assert standard_logging_object["stream"] is not True
    finally:
        # Restore original callbacks to ensure test isolation
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_async_success_handler_truncates_large_base64_off_the_event_loop(monkeypatch):
    """The standard logging payload's base64 scan of a large multimodal request must not run on the loop thread."""
    import threading

    from litellm.litellm_core_utils import logging_utils

    loop_thread = threading.get_ident()
    scan_threads: list[int] = []
    original_scan = logging_utils._truncate_base64_in_string

    def recording_scan(value: str) -> str:
        scan_threads.append(threading.get_ident())
        return original_scan(value)

    monkeypatch.setattr(logging_utils, "_truncate_base64_in_string", recording_scan)
    monkeypatch.setattr(logging_utils, "BASE64_TRUNCATION_OFFLOAD_THRESHOLD_CHARS", 1_000)

    logged = asyncio.Event()
    captured: dict = {}

    class CaptureLogger(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            captured["standard_logging_object"] = kwargs["standard_logging_object"]
            logged.set()

    monkeypatch.setattr(litellm, "callbacks", [CaptureLogger()])
    payload = "L" * 20_000
    await litellm.acompletion(
        model="openai/gpt-5.6",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{payload}"}},
                ],
            }
        ],
        mock_response="ok",
    )
    await asyncio.wait_for(logged.wait(), timeout=10)

    logged_url = captured["standard_logging_object"]["messages"][0]["content"][1]["image_url"]["url"]
    assert "base64_data truncated" in logged_url
    assert payload not in logged_url
    assert scan_threads
    assert loop_thread not in scan_threads


@pytest.mark.asyncio
async def test_anthropic_messages_logs_a_base64_image_source_as_a_size_placeholder(monkeypatch):
    logged: Final = asyncio.Event()
    captured: Final[dict[str, StandardLoggingPayload]] = {}  # mutable-ok: the callback hands its payload back here

    class CaptureLogger(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            captured["standard_logging_object"] = kwargs["standard_logging_object"]
            logged.set()

    monkeypatch.setattr(litellm, "callbacks", [CaptureLogger()])
    payload: Final = "P" * 300_000
    await litellm.anthropic.messages.acreate(
        model="anthropic/claude-haiku-5-5",
        max_tokens=10,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": payload}},
                ],
            }
        ],
        mock_response="ok",
    )
    await asyncio.wait_for(logged.wait(), timeout=10)

    logged_source: Final = captured["standard_logging_object"]["messages"][0]["content"][1]["source"]
    assert logged_source == {
        "type": "base64",
        "media_type": "image/png",
        "data": f"[base64_data truncated: {format_base64_size(len(payload))}]",
    }


@pytest.mark.parametrize(
    ("async_flag", "for_async_request"),
    [
        ("acompletion", False),
        ("aresponses", False),
        ("allm_passthrough_route", False),
        ("aanthropic_messages", False),
        ("agenerate_content", False),
        ("agenerate_content_stream", False),
        (None, True),
    ],
)
def test_success_handler_skips_sync_callbacks_for_async_requests(
    logging_obj: LitellmLogging, async_flag: str | None, for_async_request: bool
) -> None:
    from litellm.integrations.custom_logger import CustomLogger

    class DummyLogger(CustomLogger):
        async def async_log_success_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            return None

    logging_obj.stream = False  # simulate non-streaming request where sync callbacks would normally run
    logging_obj.model_call_details["litellm_params"] = {async_flag: True} if async_flag else {}
    logging_obj.litellm_params = logging_obj.model_call_details["litellm_params"]

    dummy_logger = DummyLogger()
    dummy_logger.log_success_event = MagicMock()
    dummy_logger.log_stream_event = MagicMock()

    logging_obj.dynamic_async_success_callbacks = [dummy_logger]

    model_response = ModelResponse(
        id="resp-123",
        model="gpt-4o-mini",
        choices=[
            {
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )

    with patch.object(
        logging_obj,
        "get_combined_callback_list",
        return_value=[dummy_logger],
    ):
        logging_obj.success_handler(result=model_response, for_async_request=for_async_request)

    dummy_logger.log_success_event.assert_not_called()
    dummy_logger.log_stream_event.assert_not_called()


@pytest.mark.parametrize("call_type", ["completion", "responses"])
@pytest.mark.parametrize("for_async_request", [False, True])
def test_success_handler_runs_sync_callbacks_for_sync_requests(
    logging_obj: LitellmLogging, call_type: str, for_async_request: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure sync success callbacks execute when call type is sync (completion/responses)."""
    from litellm.integrations.custom_logger import CustomLogger

    class DummyLogger(CustomLogger):
        pass

    logging_obj.stream = False
    logging_obj.call_type = call_type
    logging_obj.model_call_details["litellm_params"] = {}
    logging_obj.litellm_params = {}

    dummy_logger = DummyLogger()
    dummy_logger.log_success_event = MagicMock()
    dummy_logger.log_stream_event = MagicMock()

    model_response = ModelResponse(
        id="resp-123",
        model="gpt-4o-mini",
        choices=[
            {
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )

    logging_obj.dynamic_success_callbacks = [dummy_logger]
    logging_obj.dynamic_async_success_callbacks = []
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    logging_obj.success_handler(result=model_response, for_async_request=for_async_request)

    dummy_logger.log_success_event.assert_called_once()
    dummy_logger.log_stream_event.assert_not_called()


def test_sync_success_callbacks_run_when_litellm_params_is_a_params_model(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.types.router import GenericLiteLLMParams

    class DummyLogger(CustomLogger):
        pass

    logging_obj.stream = False
    logging_obj.call_type = "completion"
    logging_obj.model_call_details["litellm_params"] = GenericLiteLLMParams()
    dummy_logger = DummyLogger()
    dummy_logger.log_success_event = MagicMock()
    logging_obj.dynamic_success_callbacks = [dummy_logger]
    logging_obj.dynamic_async_success_callbacks = []
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])

    logging_obj.success_handler(
        result=ModelResponse(
            id="resp-123",
            model="gpt-4o-mini",
            choices=[{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop", "index": 0}],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )
    )

    dummy_logger.log_success_event.assert_called_once()


@pytest.mark.parametrize(("extra_params", "expected"), [({}, True), ({"no-log": True}, False)])
def test_should_run_callback_reads_no_log_from_a_params_model(
    logging_obj: LitellmLogging,
    monkeypatch: pytest.MonkeyPatch,
    extra_params: dict[str, object],
    expected: bool,
) -> None:
    from litellm.types.router import GenericLiteLLMParams

    monkeypatch.setattr(litellm, "global_disable_no_log_param", False)

    should_run: Final = logging_obj.should_run_callback(
        callback="langfuse", litellm_params=GenericLiteLLMParams(**extra_params), event_hook="success_handler"
    )

    assert should_run is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("different_headers", [False, True])
async def test_completed_success_preserves_generic_logger_configuration(
    monkeypatch: pytest.MonkeyPatch, different_headers: bool
) -> None:
    from litellm.integrations.generic_api.generic_api_callback import GenericAPILogger

    first: Final = GenericAPILogger(
        endpoint="https://logs.example.test/events",
        headers={"Authorization": "Bearer first"},
        event_types=["llm_api_success"],
    )
    second: Final = GenericAPILogger(
        endpoint="https://logs.example.test/events",
        headers={"Authorization": "Bearer second" if different_headers else "Bearer first"},
        event_types=["llm_api_success"] if different_headers else ["llm_api_failure"],
    )
    monkeypatch.setattr(litellm, "success_callback", [first])
    monkeypatch.setattr(litellm, "_async_success_callback", [second])
    monkeypatch.setattr(litellm, "generic_api_use_v1", False)
    logging_obj: Final = _async_request_logging_obj("distinct-generic-loggers", [])
    response: Final = ModelResponse(id="chatcmpl-distinct-generic-loggers")
    now: Final = datetime.datetime(2026, 1, 1)

    await logging_obj.async_success_handler(response, now, now)

    assert len(first.log_queue) == 1
    assert first.log_queue[0]["id"] == response.id
    if different_headers:
        assert second.log_queue == first.log_queue
    else:
        assert second.log_queue == []


@pytest.mark.asyncio
@pytest.mark.parametrize("registration", ["sync", "async", "overlapping", "equivalent", "distinct"])
@pytest.mark.parametrize("kind", ["sync", "async", "dual"])
@pytest.mark.parametrize("compatibility_first", [False, True])
async def test_completed_success_selects_one_implemented_hook(
    monkeypatch: pytest.MonkeyPatch, registration: str, kind: str, compatibility_first: bool
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from queue import SimpleQueue

    events: Final[SimpleQueue[tuple[str, str, object, int]]] = SimpleQueue()
    loop_thread: Final = threading.get_ident()

    def record(hook: str, kwargs: dict[str, object], response_obj: object) -> None:
        assert isinstance(response_obj, ModelResponse)
        events.put((hook, response_obj.id, kwargs["response_cost"], threading.get_ident()))

    class SyncRecorder(CustomLogger):
        def log_success_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            record("sync", kwargs, response_obj)

    class AsyncRecorder(CustomLogger):
        async def async_log_success_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            record("async", kwargs, response_obj)

    class DualRecorder(CustomLogger):
        def log_success_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            record("sync", kwargs, response_obj)

        async def async_log_success_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            record("async", kwargs, response_obj)

    recorder: Final = {"sync": SyncRecorder, "async": AsyncRecorder, "dual": DualRecorder}[kind]
    callback: Final = recorder()
    async_callback: Final = (
        recorder(turn_off_message_logging=registration == "distinct")
        if registration in ("equivalent", "distinct")
        else callback
    )
    monkeypatch.setattr(litellm, "success_callback", [callback] if registration != "async" else [])
    monkeypatch.setattr(litellm, "_async_success_callback", [async_callback] if registration != "sync" else [])
    logging_obj: Final = _async_request_logging_obj("completed-hook", [])
    response: Final = ModelResponse(id="chatcmpl-completed-hook")
    now: Final = datetime.datetime.now()

    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(litellm_logging, "executor", pool)
        if compatibility_first:
            logging_obj.handle_sync_success_callbacks_for_async_calls(response, now, now)
        await logging_obj.async_success_handler(response, now, now)
        logging_obj.handle_sync_success_callbacks_for_async_calls(response, now, now)

    expected_count: Final = 2 if registration in ("equivalent", "distinct") else 1
    assert events.qsize() == expected_count
    for _ in range(expected_count):
        hook, response_id, cost, thread_id = events.get_nowait()
        assert hook == ("sync" if kind == "sync" else "async")
        assert response_id == response.id
        assert cost == logging_obj.model_call_details["response_cost"]
        assert (thread_id == loop_thread) is (kind != "sync")


@pytest.mark.parametrize("for_async_request,split_registries", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("private_first", [False, True])
@pytest.mark.parametrize("response_kind", ["responses", "completion"])
def test_sync_success_redacts_only_opted_out_loggers(
    monkeypatch: pytest.MonkeyPatch,
    for_async_request: bool,
    split_registries: bool,
    private_first: bool,
    response_kind: str,
) -> None:
    from queue import SimpleQueue

    events: Final[SimpleQueue[tuple[bool, str]]] = SimpleQueue()

    class PayloadRecorder(CustomLogger):
        def log_success_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            events.put((self.turn_off_message_logging, json.dumps(kwargs["standard_logging_object"])))

    private_logger: Final = PayloadRecorder(turn_off_message_logging=True)
    public_logger: Final = PayloadRecorder()
    callbacks: Final = [private_logger, public_logger] if private_first else [public_logger, private_logger]
    monkeypatch.setattr(litellm, "success_callback", callbacks[:1] if split_registries else callbacks)
    monkeypatch.setattr(litellm, "_async_success_callback", callbacks[1:] if split_registries else [])
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    logging_obj: Final = LitellmLogging(
        model="openai/gpt-6.1-sol",
        messages=[{"role": "user", "content": "private-request-marker"}],
        stream=False,
        call_type="aget_responses",
        start_time=datetime.datetime.now(),
        litellm_call_id="callback-redaction",
        function_id="callback-redaction",
    )
    logging_obj.update_environment_variables(litellm_params={}, optional_params={}, custom_llm_provider="openai")
    response: Final = (
        _responses_api_response_with_text("private-response-marker")
        if response_kind == "responses"
        else ModelResponse(
            id="chatcmpl-private",
            model="openai/gpt-6.1-sol",
            choices=[{"message": {"role": "assistant", "content": "private-response-marker"}}],
            usage=Usage(prompt_tokens=11, completion_tokens=7, total_tokens=18),
        )
    )
    logging_obj.success_handler(result=response, for_async_request=for_async_request)

    assert events.qsize() == 2
    payloads: Final = dict(events.get_nowait() for _ in range(2))
    assert "private-request-marker" not in payloads[True]
    assert "private-response-marker" not in payloads[True]
    assert REDACTED_BY_LITELLM in payloads[True]
    assert "private-request-marker" in payloads[False]
    assert "private-response-marker" in payloads[False]
    private_payload, public_payload = json.loads(payloads[True]), json.loads(payloads[False])
    assert private_payload["total_tokens"] == public_payload["total_tokens"]
    assert private_payload["response"]["usage"] == public_payload["response"]["usage"]
    assert private_payload["response"]["usage"]["total_tokens"] == response.usage.total_tokens
    assert private_payload["response"]["id"] == public_payload["response"]["id"]
    assert private_payload["response"]["model"] == public_payload["response"]["model"]
    assert private_payload["response_cost"] == public_payload["response_cost"]
    assert "private-response-marker" in response.model_dump_json()


class _PhaseRecordingLogger(CustomLogger):
    """Records whether each success callback ran inside the post-response phase."""

    def __init__(self) -> None:
        super().__init__()
        self.phases: list[bool] = []

    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.phases.append(in_post_response_phase())

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.phases.append(in_post_response_phase())


def _success_response() -> ModelResponse:
    return ModelResponse(
        id="resp-123",
        model="gpt-4o-mini",
        choices=[{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop", "index": 0}],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )


def test_success_handler_runs_sync_callbacks_in_the_post_response_phase(logging_obj):
    """Service spans logged by success callbacks must detach from the request trace even
    while the server span is still open, so the callbacks run inside the phase marker."""
    logging_obj.stream = False
    logging_obj.model_call_details["litellm_params"] = {}
    logging_obj.litellm_params = {}
    recorder = _PhaseRecordingLogger()

    with patch.object(logging_obj, "get_combined_callback_list", return_value=[recorder]):
        logging_obj.success_handler(result=_success_response())

    assert recorder.phases == [True], "log_success_event must observe the post-response phase"
    assert in_post_response_phase() is False, "the phase must end with the handler"


@pytest.mark.asyncio
async def test_async_success_handler_runs_async_callbacks_in_the_post_response_phase(logging_obj):
    logging_obj.stream = False
    logging_obj.model_call_details["litellm_params"] = {"acompletion": True}
    logging_obj.litellm_params = logging_obj.model_call_details["litellm_params"]
    recorder = _PhaseRecordingLogger()

    with patch.object(logging_obj, "get_combined_callback_list", return_value=[recorder]):
        await logging_obj.async_success_handler(
            result=_success_response(),
            start_time=datetime.datetime.now(datetime.timezone.utc),
            end_time=datetime.datetime.now(datetime.timezone.utc),
        )

    assert recorder.phases == [True], "async_log_success_event must observe the post-response phase"
    assert in_post_response_phase() is False, "the phase must not leak into the request task"


@pytest.mark.parametrize("stream", [True, False], ids=["streaming", "non_streaming"])
def test_reused_logging_obj_does_not_report_the_previous_attempts_first_token(logging_obj, stream: bool):
    """A fallback reuses the request's logging object but runs in its own window.

    When the first attempt already recorded a first-token time, the fallback must not
    report it. Otherwise ``completion_start_time`` lands before the attempt's
    ``start_time``, the callbacks see a negative TTFT, and latency-based routing caches
    a negative sample that empties its buffer window.
    """
    logging_obj.stream = stream
    logging_obj.model_call_details["litellm_params"] = {}
    logging_obj.litellm_params = {}

    first_attempt_start: Final = datetime.datetime(2026, 1, 1, 12, 0, 0)
    logging_obj.update_completion_start_time(first_attempt_start + datetime.timedelta(seconds=1))
    fallback_start: Final = first_attempt_start + datetime.timedelta(seconds=600)
    fallback_end: Final = fallback_start + datetime.timedelta(seconds=5)

    observed: dict[str, object] = {}

    class Recorder(CustomLogger):
        def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
            observed["completion_start_time"] = kwargs.get("completion_start_time")

    with patch.object(logging_obj, "get_combined_callback_list", return_value=[Recorder()]):
        logging_obj.success_handler(
            result=_success_response(),
            start_time=fallback_start,
            end_time=fallback_end,
        )

    completion_start_time: Final = observed["completion_start_time"]
    assert isinstance(completion_start_time, datetime.datetime)
    assert completion_start_time >= fallback_start, (
        "the fallback attempt reported a first-token time that predates its own start"
    )


def test_is_sync_litellm_request():
    assert LitellmLogging.is_sync_litellm_request({}) is True
    assert LitellmLogging.is_sync_litellm_request({"acompletion": True}) is False
    assert LitellmLogging.is_sync_litellm_request({"allm_passthrough_route": True}) is False
    assert LitellmLogging.is_sync_litellm_request({"_arealtime": True}) is False
    assert LitellmLogging.is_sync_litellm_request({"aanthropic_messages": True}) is False
    assert LitellmLogging.is_sync_litellm_request({"agenerate_content": True}) is False
    assert LitellmLogging.is_sync_litellm_request({"agenerate_content_stream": True}) is False
    assert LitellmLogging.is_sync_litellm_request({"aanthropic_messages": False}) is True


def test_get_litellm_params_propagates_allm_passthrough_route():
    """`allm_passthrough_route=True` set on kwargs by the async passthrough entrypoint
    must land in `litellm_params` so `_is_sync_litellm_request` sees it and the
    request is classified as async. Regression guard for LIT-4192."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params

    params = get_litellm_params(allm_passthrough_route=True)
    assert params.get("allm_passthrough_route") is True
    assert LitellmLogging.is_sync_litellm_request(params) is False


@pytest.mark.asyncio
async def test_dispatch_success_handlers_invokes_callbacks_once_for_final_stream(
    logging_obj,
):
    """Second final-stream dispatch must not re-export (CSW + deferred guardrail paths)."""
    import litellm
    from litellm.integrations.custom_logger import CustomLogger

    class MockCallback(CustomLogger):
        pass

    mock_callback = MockCallback()
    original_async_callbacks = list(litellm._async_success_callback or [])
    litellm._async_success_callback = [mock_callback]

    result = ModelResponse(
        id="resp-dedupe",
        model="gpt-4o-mini",
        choices=[
            {
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )

    try:
        logging_obj.stream = True
        logging_obj.model_call_details["litellm_params"] = {"acompletion": True}

        with (
            patch.object(mock_callback, "async_log_success_event", new_callable=AsyncMock) as mock_async_log,
            patch.object(mock_callback, "log_success_event") as mock_sync_log,
            patch.object(
                logging_obj,
                "_success_handler_helper_fn",
                return_value=(time.time(), time.time(), result),
            ),
            patch.object(
                logging_obj,
                "_get_assembled_streaming_response",
                return_value=result,
            ),
            patch.object(
                logging_obj,
                "_should_run_sync_callbacks_for_async_calls",
                return_value=True,
            ),
        ):
            await logging_obj.dispatch_success_handlers(result=result)
            await logging_obj.dispatch_success_handlers(result=result)

        mock_async_log.assert_awaited_once()
        mock_sync_log.assert_not_called()
    finally:
        litellm._async_success_callback = original_async_callbacks


@pytest.mark.asyncio
async def test_dispatch_success_handlers_sync_path_invokes_callback_once_for_final_stream(
    logging_obj,
):
    """Sync dispatch path must also dedupe when dispatch is called twice."""
    import litellm
    from litellm.integrations.custom_logger import CustomLogger

    class MockCallback(CustomLogger):
        pass

    mock_callback = MockCallback()
    original_success_callbacks = list(litellm.success_callback or [])
    litellm.success_callback = [mock_callback]

    result = ModelResponse(
        id="resp-sync-dedupe",
        model="gpt-4o-mini",
        choices=[
            {
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )

    try:
        logging_obj.stream = True
        logging_obj.model_call_details["litellm_params"] = {}

        with (
            patch.object(mock_callback, "log_success_event") as mock_sync_log,
            patch.object(mock_callback, "async_log_success_event", new_callable=AsyncMock) as mock_async_log,
            patch.object(
                logging_obj,
                "_success_handler_helper_fn",
                return_value=(time.time(), time.time(), result),
            ),
            patch.object(
                logging_obj,
                "_get_assembled_streaming_response",
                return_value=result,
            ),
        ):
            await logging_obj.dispatch_success_handlers(result=result)
            await logging_obj.dispatch_success_handlers(result=result)

        mock_sync_log.assert_called_once()
        mock_async_log.assert_not_awaited()
    finally:
        litellm.success_callback = original_success_callbacks


@pytest.mark.asyncio
async def test_dispatch_prefer_async_handlers_runs_legacy_callbacks(
    logging_obj,
):
    """``prefer_async_handlers`` must not skip executor.submit for string callbacks."""
    result = ModelResponse(
        id="resp-prefer-async",
        model="gpt-4o-mini",
        choices=[
            {
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
    )

    logging_obj.stream = True
    logging_obj.model_call_details["litellm_params"] = {}

    with (
        patch.object(logging_obj, "async_success_handler", new_callable=AsyncMock) as mock_async,
        patch.object(logging_obj, "success_handler", new_callable=MagicMock) as mock_sync,
        patch.object(
            logging_obj,
            "_should_run_sync_callbacks_for_async_calls",
            return_value=True,
        ),
        patch("litellm.litellm_core_utils.litellm_logging.executor.submit") as mock_submit,
    ):
        await logging_obj.dispatch_success_handlers(
            result=result,
            prefer_async_handlers=True,
        )

    mock_async.assert_awaited_once()
    mock_sync.assert_not_called()
    mock_submit.assert_called_once()


@pytest.mark.asyncio
async def test_dispatch_success_handlers_invokes_async_callback_for_pass_through(
    logging_obj,
):
    """Pass-through must use async_success_handler (CustomLogger skips sync success_handler)."""
    import litellm
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.types.utils import CallTypes

    class MockCallback(CustomLogger):
        pass

    mock_callback = MockCallback()
    original_async_callbacks = list(litellm._async_success_callback or [])
    litellm._async_success_callback = [mock_callback]

    logging_obj.call_type = CallTypes.pass_through.value
    logging_obj.stream = False
    logging_obj.model_call_details["litellm_params"] = {}

    try:
        with (
            patch.object(mock_callback, "async_log_success_event", new_callable=AsyncMock) as mock_async_log,
            patch.object(mock_callback, "log_success_event") as mock_sync_log,
        ):
            await logging_obj.dispatch_success_handlers(result={"id": "pt-1"})

        mock_async_log.assert_awaited_once()
        mock_sync_log.assert_not_called()
    finally:
        litellm._async_success_callback = original_async_callbacks


@pytest.mark.asyncio
async def test_dispatch_failure_handlers_prefer_async_does_not_submit_sync_handler(
    logging_obj,
):
    """prefer_async_handlers must await async_failure_handler and never submit the sync failure_handler.

    Submitting the sync ``failure_handler`` while awaiting ``async_failure_handler``
    lets both mutate the shared logging_obj at once, which is the concurrent-mutation
    crash this dispatch guard exists to prevent.
    """
    exception = ValueError("boom")
    traceback_exception = "traceback"

    logging_obj.model_call_details["litellm_params"] = {}

    with (
        patch.object(logging_obj, "async_failure_handler", new_callable=AsyncMock) as mock_async,
        patch.object(logging_obj, "failure_handler", new_callable=MagicMock) as mock_sync,
        patch.object(
            logging_obj,
            "_should_run_sync_failure_callbacks_for_async_calls",
            return_value=False,
        ),
        patch("litellm.litellm_core_utils.litellm_logging.executor.submit") as mock_submit,
    ):
        await logging_obj.dispatch_failure_handlers(
            exception,
            traceback_exception,
            prefer_async_handlers=True,
        )

    mock_async.assert_awaited_once_with(exception, traceback_exception)
    mock_sync.assert_not_called()
    mock_submit.assert_not_called()


@pytest.mark.asyncio
async def test_dispatch_failure_handlers_async_completes_before_sync_submit(
    logging_obj,
):
    """The async failure handler must fully finish before the legacy sync handler is scheduled.

    Ordering proves there is no window where both handlers touch the shared
    logging_obj concurrently: the sync submit only happens after the await returns.
    """
    exception = ValueError("boom")
    traceback_exception = "traceback"
    events: list[str] = []

    async def _async_failure(exc, tb, **kwargs):
        events.append("async_start")
        await asyncio.sleep(0)
        events.append("async_end")

    def _submit(*args, **kwargs):
        events.append("sync_submit")

    logging_obj.model_call_details["litellm_params"] = {}

    with (
        patch.object(logging_obj, "async_failure_handler", side_effect=_async_failure),
        patch.object(logging_obj, "failure_handler", new_callable=MagicMock),
        patch.object(
            logging_obj,
            "_should_run_sync_failure_callbacks_for_async_calls",
            return_value=True,
        ),
        patch(
            "litellm.litellm_core_utils.litellm_logging.executor.submit",
            side_effect=_submit,
        ),
    ):
        await logging_obj.dispatch_failure_handlers(
            exception,
            traceback_exception,
            prefer_async_handlers=True,
        )

    assert events == ["async_start", "async_end", "sync_submit"]


@pytest.mark.asyncio
async def test_dispatch_failure_handlers_submits_sync_handler_when_task_is_cancelled(
    logging_obj,
):
    """Cancelling the dispatch task mid-await still submits the sync failure_handler.

    Router failure paths fire the dispatcher with ``asyncio.create_task`` and raise
    right away. When the event loop is torn down before the task finishes (a short
    ``asyncio.run`` in the SDK), the cancelled task must still hand the sync callbacks
    to the executor, as the old raw-thread path did, and only once the async handler
    has stopped.
    """
    exception = ValueError("boom")
    traceback_exception = "traceback"
    events: list[str] = []
    async_started = asyncio.Event()

    async def _async_failure(exc, tb, **kwargs):
        events.append("async_start")
        async_started.set()
        await asyncio.sleep(10)
        events.append("async_end")

    def _submit(*args, **kwargs):
        events.append("sync_submit")

    logging_obj.model_call_details["litellm_params"] = {}

    with (
        patch.object(logging_obj, "async_failure_handler", side_effect=_async_failure),
        patch.object(logging_obj, "failure_handler", new_callable=MagicMock),
        patch.object(
            logging_obj,
            "_should_run_sync_failure_callbacks_for_async_calls",
            return_value=True,
        ),
        patch(  # test-quality-ok: the executor submit is the observable
            "litellm.litellm_core_utils.litellm_logging.executor.submit",
            side_effect=_submit,
        ),
    ):
        task = asyncio.create_task(
            logging_obj.dispatch_failure_handlers(
                exception,
                traceback_exception,
                prefer_async_handlers=True,
            )
        )
        await async_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert events == ["async_start", "sync_submit"]


@pytest.mark.asyncio
async def test_dispatch_failure_handlers_submits_sync_handler_for_failure_only_callbacks(
    logging_obj,
):
    """A sync failure callback must still run when only failure callbacks are configured.

    The legacy thread-based path always submitted the sync failure_handler, so gating it on
    the success callback list would silently drop failure logging for any deployment that
    registers only failure callbacks and no success callbacks. This drives the real predicate
    (unmocked), so gating the sync failure handler on the success list fails this test.
    """
    exception = ValueError("boom")
    traceback_exception = "traceback"

    def _sync_failure_callback(*args, **kwargs):
        return None

    logging_obj.model_call_details["litellm_params"] = {}
    logging_obj.dynamic_success_callbacks = None
    logging_obj.dynamic_failure_callbacks = None

    with (
        patch.object(litellm, "success_callback", []),
        patch.object(litellm, "failure_callback", [_sync_failure_callback]),
        patch.object(logging_obj, "async_failure_handler", new_callable=AsyncMock),
        patch.object(logging_obj, "failure_handler", new_callable=MagicMock) as mock_sync,
        patch("litellm.litellm_core_utils.litellm_logging.executor.submit") as mock_submit,
    ):
        await logging_obj.dispatch_failure_handlers(
            exception,
            traceback_exception,
            prefer_async_handlers=True,
        )

    mock_submit.assert_called_once_with(mock_sync, exception, traceback_exception, for_async_request=True)


@pytest.mark.asyncio
async def test_dispatch_failure_handlers_sync_sdk_shortcut_runs_sync_handler_inline(
    logging_obj,
):
    """A sync-SDK request (prefer_async_handlers=False) runs failure_handler inline.

    ``async for`` over a stream from ``completion()`` passes prefer_async_handlers=True; a
    plain sync request leaves it False, so the legacy sync handler runs directly and the
    async handler is never awaited, matching dispatch_success_handlers.
    """
    exception = ValueError("boom")
    traceback_exception = "traceback"

    logging_obj.model_call_details["litellm_params"] = {}

    with (
        patch.object(logging_obj, "async_failure_handler", new_callable=AsyncMock) as mock_async,
        patch.object(logging_obj, "failure_handler", new_callable=MagicMock) as mock_sync,
        patch("litellm.litellm_core_utils.litellm_logging.executor.submit") as mock_submit,
    ):
        await logging_obj.dispatch_failure_handlers(
            exception,
            traceback_exception,
            prefer_async_handlers=False,
        )

    mock_sync.assert_called_once_with(exception, traceback_exception)
    mock_async.assert_not_awaited()
    mock_submit.assert_not_called()


def test_success_handler_skips_guardrail_logging_hook_when_disabled(logging_obj):
    """Ensure CustomGuardrail logging_hook is skipped when should_run_guardrail is False."""
    import datetime

    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.integrations.shadow_eval_logger import GuardrailRequestSnapshot
    from litellm.types.guardrails import GuardrailEventHooks

    class DummyGuardrail(CustomGuardrail):
        pass

    class DummyLogger(CustomLogger):
        pass

    logging_obj.stream = False
    snapshot: Final = GuardrailRequestSnapshot.capture(
        {"messages": [{"role": "user", "content": "approved"}]},
        {"standard_logging_guardrail_information": [{"guardrail_mode": "pre_call"}]},
    )
    assert snapshot is not None
    logging_obj.shadow_eval_request_snapshot = snapshot

    model_response = ModelResponse(
        id="resp-guardrail-skip",
        model="gpt-4o-mini",
        choices=[
            {
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )

    guardrail = DummyGuardrail(
        guardrail_name="dummy-guardrail",
        event_hook=GuardrailEventHooks.logging_only,
    )
    guardrail.should_run_guardrail = MagicMock(return_value=False)
    guardrail.logging_hook = MagicMock(return_value=(logging_obj.model_call_details, model_response))

    dummy_logger = DummyLogger()
    dummy_logger.logging_hook = MagicMock(return_value=(logging_obj.model_call_details, model_response))

    with patch.object(
        logging_obj,
        "get_combined_callback_list",
        return_value=[guardrail, dummy_logger],
    ):
        logging_obj.success_handler(
            result=model_response,
            start_time=datetime.datetime.now(),
            end_time=datetime.datetime.now(),
            cache_hit=False,
        )

    guardrail.should_run_guardrail.assert_called_once()
    guardrail_call_kwargs = guardrail.should_run_guardrail.call_args.kwargs
    assert guardrail_call_kwargs["event_type"] == GuardrailEventHooks.logging_only
    guardrail.logging_hook.assert_not_called()
    dummy_logger.logging_hook.assert_called_once()
    assert logging_obj.shadow_eval_request_snapshot is snapshot


def test_success_handler_runs_guardrail_logging_hook_when_enabled(logging_obj):
    """Ensure CustomGuardrail logging_hook runs when should_run_guardrail is True."""
    import datetime

    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.integrations.shadow_eval_logger import GuardrailRequestSnapshot
    from litellm.types.guardrails import GuardrailEventHooks

    class DummyGuardrail(CustomGuardrail):
        pass

    logging_obj.stream = False
    logging_obj.shadow_eval_request_snapshot = GuardrailRequestSnapshot.capture(
        {"messages": [{"role": "user", "content": "approved"}]},
        {"standard_logging_guardrail_information": [{"guardrail_mode": "pre_call"}]},
    )
    assert logging_obj.shadow_eval_request_snapshot is not None

    model_response = ModelResponse(
        id="resp-guardrail-run",
        model="gpt-4o-mini",
        choices=[
            {
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )

    guardrail = DummyGuardrail(
        guardrail_name="dummy-guardrail",
        event_hook=GuardrailEventHooks.logging_only,
    )
    guardrail.should_run_guardrail = MagicMock(return_value=True)

    def _guardrail_logging_hook(kwargs, result, call_type):
        updated_kwargs = dict(kwargs)
        updated_kwargs["guardrail_hook_ran"] = True
        return updated_kwargs, result

    guardrail.logging_hook = MagicMock(side_effect=_guardrail_logging_hook)

    with patch.object(
        logging_obj,
        "get_combined_callback_list",
        return_value=[guardrail],
    ):
        logging_obj.success_handler(
            result=model_response,
            start_time=datetime.datetime.now(),
            end_time=datetime.datetime.now(),
            cache_hit=False,
        )

    guardrail.should_run_guardrail.assert_called_once()
    guardrail_call_kwargs = guardrail.should_run_guardrail.call_args.kwargs
    assert guardrail_call_kwargs["event_type"] == GuardrailEventHooks.logging_only
    guardrail.logging_hook.assert_called_once()
    assert logging_obj.model_call_details.get("guardrail_hook_ran") is True
    assert logging_obj.shadow_eval_request_snapshot is None


@pytest.mark.asyncio
@pytest.mark.parametrize("hook_mode", ["disabled", "mask", "raises"])
@pytest.mark.parametrize("stream", [False, True])
async def test_shadow_snapshot_stays_private_and_is_invalidated_before_logging_guardrails(
    monkeypatch: pytest.MonkeyPatch, hook_mode: Literal["disabled", "mask", "raises"], stream: bool
) -> None:
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.integrations.shadow_eval_logger import GuardrailRequestSnapshot, ShadowEvalLogger
    from litellm.types.guardrails import GuardrailEventHooks

    shadow_snapshots: Final[list[GuardrailRequestSnapshot | None]] = []
    hook_snapshots: Final[list[GuardrailRequestSnapshot | None]] = []
    other_payloads: Final[list[Mapping[str, object]]] = []
    prisma_reads: Final[list[bool]] = []

    def no_prisma() -> None:
        prisma_reads.append(True)

    class RecordingShadowLogger(ShadowEvalLogger):
        async def async_log_success_event(
            self,
            kwargs: Mapping[str, object],
            response_obj: object,
            start_time: object,
            end_time: object,
            *,
            guardrail_snapshot: GuardrailRequestSnapshot | None = None,
        ) -> None:
            shadow_snapshots.append(guardrail_snapshot)
            await super().async_log_success_event(
                kwargs, response_obj, start_time, end_time, guardrail_snapshot=guardrail_snapshot
            )

    class RecordingLogger(CustomLogger):
        async def async_log_success_event(
            self,
            kwargs: Mapping[str, object],
            response_obj: object,
            start_time: object,
            end_time: object,
        ) -> None:
            other_payloads.append(kwargs)

    class LoggingGuardrail(CustomGuardrail):
        async def async_logging_hook(
            self,
            kwargs: dict[str, object],
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:
            hook_snapshots.append(logging_obj.shadow_eval_request_snapshot)
            if hook_mode == "raises":
                raise RuntimeError("logging guardrail failed without recording history")
            return {**kwargs, "messages": [{"role": "user", "content": "masked"}]}, result

    metadata: Final = {
        "standard_logging_guardrail_information": [{"guardrail_mode": "pre_call"}],
        "user_api_key_hash": "test-key",
    }
    snapshot: Final = GuardrailRequestSnapshot.capture(
        {"messages": [{"role": "user", "content": "snapshot-only"}]},
        metadata,
    )
    assert snapshot is not None
    shadow: Final = RecordingShadowLogger(prisma_provider=no_prisma, jobs_cache=InMemoryCache())
    guardrail: Final = LoggingGuardrail(
        guardrail_name="late-mask",
        default_on=True,
        event_hook=GuardrailEventHooks.pre_call if hook_mode == "disabled" else GuardrailEventHooks.logging_only,
    )
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    logging_obj: Final = LitellmLogging(
        model="test-model",
        messages=[],
        stream=stream,
        call_type="anthropic_messages",
        start_time=datetime.datetime.now(),
        litellm_call_id="private-snapshot",
        function_id="private-snapshot",
        dynamic_async_success_callbacks=[shadow, RecordingLogger(), guardrail],
    )
    logging_obj.update_messages([{"role": "user", "content": "logged input"}])
    logging_obj.update_environment_variables(litellm_params={"metadata": metadata}, optional_params={})
    logging_obj.shadow_eval_request_snapshot = snapshot
    payload: Final = {
        "id": "private-snapshot",
        "call_type": "anthropic_messages",
        "metadata": metadata,
        "model_group": "test-model",
        "model_parameters": {},
    }

    await logging_obj.async_success_handler(result=ModelResponse(), standard_logging_object=payload)

    assert shadow_snapshots == ([snapshot] if hook_mode == "disabled" else [None])
    assert hook_snapshots == ([] if hook_mode == "disabled" else [None])
    assert prisma_reads == ([True] if hook_mode == "disabled" else [])
    assert len(other_payloads) == 1
    assert "snapshot-only" not in json.dumps(other_payloads[0], default=str)
    assert "snapshot-only" not in json.dumps(logging_obj.model_call_details, default=str)


_VLLM_PHONE: Final = "555-123-4567"
_VLLM_MASKED_MESSAGES: Final = ({"role": "user", "content": "My phone is [PHONE]"},)
_VLLM_PROMPT_FIELDS: Final = MappingProxyType(
    {
        "prompt_token_ids": [151644, 872],
        "prompt_text": f"<|im_start|>user\nMy phone is {_VLLM_PHONE}",
        "prompt_logprobs": [None, {"872": {"logprob": -1.5, "rank": 1, "decoded_token": _VLLM_PHONE}}],
    }
)

_VLLM_ASKED_FOR_PROMPT_FIELDS: Final = MappingProxyType(
    {"extra_body": {"return_token_ids": True, "return_prompt_text": True, "prompt_logprobs": 1}}
)


async def _log_vllm_response_through_a_logging_only_guardrail(
    is_async: bool,
    stream: bool,
    masks: bool,
    user_message: Mapping[str, object],
    earlier_chunks: tuple[ModelResponseStream, ...] = (),
    optional_params: Mapping[str, object] = _VLLM_ASKED_FOR_PROMPT_FIELDS,
    text_completion: bool = False,
    served_reply: str | None = None,
) -> tuple[Mapping[str, object], object, ModelResponse | TextCompletionResponse]:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.served_output_texts import record_served_output_texts, served_output_texts
    from litellm.types.guardrails import GuardrailEventHooks

    logged: Final[list[tuple[Mapping[str, object], object]]] = []

    class RecordingLogger(CustomLogger):
        def log_success_event(self, kwargs: Mapping[str, object], response_obj: object, start_time, end_time) -> None:
            logged.append((kwargs, response_obj))

        async def async_log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time, end_time
        ) -> None:
            logged.append((kwargs, response_obj))

    class LoggingOnlyGuardrail(CustomGuardrail):
        def logging_hook(self, kwargs: dict[str, object], result: object, call_type: str) -> tuple[dict, object]:
            return (
                {**kwargs, "messages": list(_VLLM_MASKED_MESSAGES)} if masks else {**kwargs, "scanned": True}
            ), result

        async def async_logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            return self.logging_hook(kwargs, result, call_type)

    callbacks: Final[list[str | Callable[..., object] | CustomLogger]] = [
        LoggingOnlyGuardrail(guardrail_name="mask", default_on=True, event_hook=GuardrailEventHooks.logging_only),
        RecordingLogger(),
    ]
    client_response: Final = (
        TextCompletionResponse(choices=[{"text": "ok", "finish_reason": "stop", "index": 0, **_VLLM_PROMPT_FIELDS}])
        if text_completion
        else ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "index": 0}],
            **_VLLM_PROMPT_FIELDS,
        )
    )
    logging_obj: Final = LitellmLogging(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        messages=[dict(user_message)],
        stream=stream,
        call_type=("a" if is_async else "") + ("text_completion" if text_completion else "completion"),
        start_time=datetime.datetime.now(),
        litellm_call_id="vllm-prompt-fields",
        function_id="vllm-prompt-fields",
        dynamic_success_callbacks=None if is_async else callbacks,
        dynamic_async_success_callbacks=callbacks if is_async else None,
    )
    logging_obj.update_environment_variables(
        litellm_params={"acompletion": is_async}, optional_params=copy.deepcopy(dict(optional_params))
    )
    if served_reply is not None:
        record_served_output_texts(logging_obj.model_call_details, served_output_texts(_chat_reply(served_reply)))

    for result in (*earlier_chunks, client_response):
        if is_async:
            await logging_obj.async_success_handler(result=result)
        else:
            logging_obj.success_handler(result=result, cache_hit=False)

    assert len(logged) == 1
    return logged[0][0], logged[0][1], client_response


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_logging_only_guardrail_that_masks_nothing_keeps_vllm_prompt_fields_on_a_reply_a_post_call_guardrail_masked(
    is_async: bool, stream: bool
) -> None:
    logged_kwargs, logged_response, _ = await _log_vllm_response_through_a_logging_only_guardrail(
        is_async, stream, False, {"role": "user", "content": "hi"}, served_reply="[MASKED]"
    )

    assert _reply_text(logged_response) == "[MASKED]"
    assert _VLLM_PHONE in json.dumps(logged_response, default=str)
    assert _VLLM_PHONE in json.dumps(logged_kwargs["standard_logging_object"]["response"], default=str)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("masks", [True, False])
async def test_a_logging_only_guardrail_drops_vllm_prompt_fields_from_the_logs_only_when_it_masks(
    is_async: bool, stream: bool, masks: bool
) -> None:
    logged_kwargs, logged_response, client_response = await _log_vllm_response_through_a_logging_only_guardrail(
        is_async, stream, masks, {"role": "user", "content": f"My phone is {_VLLM_PHONE}"}
    )

    assert (logged_kwargs["messages"] == list(_VLLM_MASKED_MESSAGES)) is masks
    assert (_VLLM_PHONE in json.dumps(logged_response, default=str)) is not masks
    assert (_VLLM_PHONE in json.dumps(logged_kwargs["standard_logging_object"]["response"], default=str)) is not masks
    assert client_response.model_dump(include=set(_VLLM_PROMPT_FIELDS)) == dict(_VLLM_PROMPT_FIELDS)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_a_logging_only_guardrail_that_masked_an_earlier_stream_chunk_drops_vllm_prompt_fields_from_the_final_log(
    is_async: bool,
) -> None:
    first_chunk: Final = ModelResponseStream(
        choices=[StreamingChoices(delta=Delta(role="assistant", content="ok"), index=0)], **_VLLM_PROMPT_FIELDS
    )

    logged_kwargs, logged_response, client_response = await _log_vllm_response_through_a_logging_only_guardrail(
        is_async,
        True,
        True,
        {"role": "user", "content": f"My phone is {_VLLM_PHONE}"},
        earlier_chunks=(first_chunk,),
    )

    assert logged_kwargs["messages"] == list(_VLLM_MASKED_MESSAGES)
    assert _VLLM_PHONE not in json.dumps(logged_response, default=str)
    assert _VLLM_PHONE not in json.dumps(logged_kwargs["standard_logging_object"]["response"], default=str)
    assert client_response.model_dump(include=set(_VLLM_PROMPT_FIELDS)) == dict(_VLLM_PROMPT_FIELDS)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_a_logging_only_guardrail_still_masks_and_drops_vllm_prompt_fields_when_the_logged_messages_cannot_be_serialized(
    is_async: bool,
) -> None:
    too_deep_to_serialize: Final = functools.reduce(lambda inner, _: {"nested": inner}, range(300), {})

    logged_kwargs, logged_response, client_response = await _log_vllm_response_through_a_logging_only_guardrail(
        is_async,
        False,
        True,
        {"role": "user", "content": f"My phone is {_VLLM_PHONE}", "metadata": too_deep_to_serialize},
    )

    assert logged_kwargs["messages"] == list(_VLLM_MASKED_MESSAGES)
    assert _VLLM_PHONE not in json.dumps(logged_response, default=str)
    assert _VLLM_PHONE not in json.dumps(logged_kwargs["standard_logging_object"]["response"], default=str)
    assert client_response.model_dump(include=set(_VLLM_PROMPT_FIELDS)) == dict(_VLLM_PROMPT_FIELDS)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("optional_params", "asked"),
    [
        ({}, False),
        ({"extra_body": {"return_token_ids": False}}, False),
        ({"extra_body": {"prompt_logprobs": 0}}, True),
        ({"return_prompt_text": True}, True),
    ],
)
async def test_a_logging_only_guardrail_that_does_not_mask_keeps_vllm_prompt_fields_only_when_the_request_asked_for_them(
    is_async: bool, optional_params: Mapping[str, object], asked: bool
) -> None:
    logged_kwargs, logged_response, client_response = await _log_vllm_response_through_a_logging_only_guardrail(
        is_async, False, False, {"role": "user", "content": "hello"}, optional_params=optional_params
    )

    assert (_VLLM_PHONE in json.dumps(logged_response, default=str)) is asked
    assert (_VLLM_PHONE in json.dumps(logged_kwargs["standard_logging_object"]["response"], default=str)) is asked
    assert client_response.model_dump(include=set(_VLLM_PROMPT_FIELDS)) == dict(_VLLM_PROMPT_FIELDS)


async def _log_a_vllm_cache_hit(
    monkeypatch: pytest.MonkeyPatch,
    cache: Cache,
    prompts: tuple[str, str],
    request_params: Mapping[str, object],
    prompt_managers: tuple[CustomLogger, ...] = (),
    hit_params: Mapping[str, object] | None = None,
) -> tuple[str, ModelResponse]:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import GuardrailEventHooks

    logged: Final[list[Mapping[str, object]]] = []

    class RecordingLogger(CustomLogger):
        async def async_log_success_event(
            self,
            kwargs: Mapping[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            logged.append(kwargs)

    class PhoneMaskingGuardrail(CustomGuardrail):
        async def async_logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            masks: Final = _VLLM_PHONE in json.dumps(kwargs.get("messages"), default=str)
            return ({**kwargs, "messages": list(_VLLM_MASKED_MESSAGES)} if masks else kwargs), result

    monkeypatch.setattr(litellm, "cache", cache)
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            *prompt_managers,
            PhoneMaskingGuardrail(guardrail_name="mask", default_on=True, event_hook=GuardrailEventHooks.logging_only),
            RecordingLogger(),
        ],
    )

    async def logged_at_least(count: int) -> None:
        while len(logged) < count:
            await asyncio.sleep(0.01)

    async def call(prompt: str, logged_after: int, params: Mapping[str, object]) -> ModelResponse:
        response: Final = await litellm.acompletion(
            model="hosted_vllm/Qwen/Qwen3-0.6B",
            messages=[{"role": "user", "content": prompt}],
            mock_response=ModelResponse(
                choices=[{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "index": 0}],
                prompt_token_ids=[151644, 872],
                prompt_text=f"<|im_start|>user\n{prompt}",
            ),
            caching=True,
            extra_body={"return_token_ids": True},
            **params,
        )
        await asyncio.wait_for(logged_at_least(logged_after), timeout=10.0)
        assert isinstance(response, ModelResponse)
        return response

    await call(prompts[0], 1, request_params)
    client_hit: Final = await call(prompts[1], 2, request_params if hit_params is None else hit_params)

    assert [kwargs.get("cache_hit") for kwargs in logged] == [None, True]
    standard_logging_object: Final = logged[1]["standard_logging_object"]
    assert isinstance(standard_logging_object, Mapping)
    return json.dumps(standard_logging_object["response"], default=str), client_hit


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [f"My phone is {_VLLM_PHONE}", "Name one primary color"])
@pytest.mark.parametrize(
    "request_params",
    [lambda: {}, lambda: {"litellm_params": {}}],
    ids=["no-litellm-params", "caller-litellm-params"],
)
async def test_an_exact_cache_hit_keeps_vllm_prompt_fields_only_when_the_logging_only_guardrail_masks_nothing(
    monkeypatch: pytest.MonkeyPatch, prompt: str, request_params: Callable[[], Mapping[str, object]]
) -> None:
    logged_hit, client_hit = await _log_a_vllm_cache_hit(
        monkeypatch, Cache(type=LiteLLMCacheType.LOCAL), (prompt, prompt), request_params()
    )

    masked: Final = _VLLM_PHONE in prompt
    assert ("prompt_token_ids" in logged_hit) is not masked
    assert _VLLM_PHONE not in logged_hit
    assert getattr(client_hit, "prompt_token_ids") == [151644, 872]


def test_a_sync_streamed_exact_cache_hit_keeps_vllm_prompt_fields_when_the_logging_only_guardrail_masks_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.types.guardrails import GuardrailEventHooks

    def sse(choice: Mapping[str, object], **top_level: object) -> str:
        return "data: " + json.dumps(
            {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "m", "choices": [choice], **top_level}
        )

    vllm_stream: Final = "\n\n".join(
        (
            sse(
                {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},
                prompt_token_ids=[151644, 872],
            ),
            sse({"index": 0, "delta": {"content": "ok"}, "finish_reason": None}),
            sse({"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}),
            "data: [DONE]",
        )
    ).encode()
    logged: Final[list[Mapping[str, object]]] = []

    class RecordingLogger(CustomLogger):
        def log_success_event(
            self,
            kwargs: Mapping[str, object],
            response_obj: object,
            start_time: datetime.datetime,
            end_time: datetime.datetime,
        ) -> None:
            logged.append(kwargs)

    class InertGuardrail(CustomGuardrail):
        def logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            return kwargs, result

    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            InertGuardrail(guardrail_name="inert", default_on=True, event_hook=GuardrailEventHooks.logging_only),
            RecordingLogger(),
        ],
    )
    client: Final = HTTPHandler(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=httpx.ByteStream(vllm_stream)))
        )
    )

    for logged_after in (1, 2):
        for _ in litellm.completion(
            model="hosted_vllm/Qwen/Qwen3-0.6B",
            messages=[{"role": "user", "content": "Name one primary color"}],
            api_base="http://vllm.test/v1",
            stream=True,
            caching=True,
            extra_body={"return_token_ids": True},
            client=client,
        ):
            pass
        deadline: Final = time.monotonic() + 10.0
        while len(logged) < logged_after and time.monotonic() < deadline:
            time.sleep(0.01)

    assert [kwargs.get("cache_hit") is True for kwargs in logged] == [False, True]
    standard_logging_object: Final = logged[1]["standard_logging_object"]
    assert isinstance(standard_logging_object, Mapping)
    assert "prompt_token_ids" in json.dumps(standard_logging_object["response"], default=str)


class _PhoneTemplate(CustomPromptManagement):
    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: object = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        filled: Final[AllMessageValues] = {
            "role": "user",
            "content": f"My phone is {(prompt_variables or {})['phone']}",
        }
        return model, [filled, *messages], non_default_params

    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: object = None,
        prompt_spec: object = None,
        tools: object = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return self.get_chat_completion_prompt(
            model, messages, non_default_params, prompt_id, prompt_variables, dynamic_callback_params
        )


@pytest.mark.asyncio
async def test_a_cache_hit_drops_vllm_prompt_fields_when_a_prompt_template_fills_in_the_prompt_after_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged_hit, _ = await _log_a_vllm_cache_hit(
        monkeypatch,
        Cache(type=LiteLLMCacheType.LOCAL),
        ("Thanks.", "Thanks."),
        {"prompt_id": "phone-note", "prompt_variables": {"phone": _VLLM_PHONE}},
        (_PhoneTemplate(),),
    )

    assert "prompt_token_ids" not in logged_hit


@pytest.mark.asyncio
async def test_a_cache_hit_keeps_vllm_prompt_fields_when_the_prompt_template_was_filled_in_before_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.types.litellm_params import PROMPT_MANAGEMENT_APPLIED

    logged_hit, _ = await _log_a_vllm_cache_hit(
        monkeypatch,
        Cache(type=LiteLLMCacheType.LOCAL),
        ("Thanks.", "Thanks."),
        {"prompt_id": "phone-note", "prompt_variables": {"phone": _VLLM_PHONE}, **PROMPT_MANAGEMENT_APPLIED},
        (_PhoneTemplate(),),
    )

    assert "prompt_token_ids" in logged_hit


@pytest.mark.asyncio
async def test_a_cache_hit_with_unreadable_tools_drops_vllm_prompt_fields_when_a_prompt_template_may_fill_in_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged_hit, _ = await _log_a_vllm_cache_hit(
        monkeypatch,
        Cache(type=LiteLLMCacheType.LOCAL),
        ("Thanks.", "Thanks."),
        {"prompt_id": "phone-note", "prompt_variables": {"phone": _VLLM_PHONE}, "tools": ["get_weather"]},
        (_PhoneTemplate(),),
    )

    assert "prompt_token_ids" not in logged_hit


@pytest.mark.asyncio
async def test_a_cache_hit_drops_vllm_prompt_fields_when_a_system_prompt_is_added_after_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged_hit, _ = await _log_a_vllm_cache_hit(
        monkeypatch,
        Cache(type=LiteLLMCacheType.LOCAL),
        ("Thanks.", "Thanks."),
        {"litellm_system_prompt": f"My phone is {_VLLM_PHONE}"},
    )

    assert "prompt_token_ids" not in logged_hit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "writer_params",
    [
        {"prompt_id": "phone-note", "prompt_variables": {"phone": _VLLM_PHONE}},
        {"litellm_system_prompt": f"My phone is {_VLLM_PHONE}"},
    ],
    ids=["prompt-template", "system-prompt"],
)
async def test_a_plain_cache_hit_drops_vllm_prompt_fields_stored_by_a_request_whose_prompt_was_filled_in_after_the_cache(
    monkeypatch: pytest.MonkeyPatch, writer_params: Mapping[str, object]
) -> None:
    logged_hit, client_hit = await _log_a_vllm_cache_hit(
        monkeypatch,
        Cache(type=LiteLLMCacheType.LOCAL),
        ("Thanks.", "Thanks."),
        writer_params,
        (_PhoneTemplate(),),
        hit_params={},
    )

    assert getattr(client_hit, "prompt_token_ids") == [151644, 872]
    assert "prompt_token_ids" not in logged_hit


def _cache_keyed_by_a_custom_function() -> tuple[Cache, Mapping[str, object]]:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    cache.get_cache_key = lambda **_: "shared"
    return cache, {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "keyed_cache",
    [
        lambda: (Cache(type=LiteLLMCacheType.LOCAL), {"cache_key": "shared"}),
        lambda: (Cache(type=LiteLLMCacheType.LOCAL), {"litellm_params": {"preset_cache_key": "shared"}}),
        lambda: (Cache(type=LiteLLMCacheType.LOCAL), {"litellm_params": {}}),
        _cache_keyed_by_a_custom_function,
    ],
    ids=["caller-cache-key", "caller-preset-cache-key", "reused-litellm-params", "custom-get-cache-key"],
)
async def test_a_cache_hit_under_a_key_not_hashed_from_the_prompt_drops_another_prompts_vllm_prompt_fields(
    monkeypatch: pytest.MonkeyPatch, keyed_cache: Callable[[], tuple[Cache, Mapping[str, object]]]
) -> None:
    cache, request_params = keyed_cache()

    logged_hit, client_hit = await _log_a_vllm_cache_hit(
        monkeypatch, cache, (f"My phone is {_VLLM_PHONE}", "Name one primary color"), request_params
    )

    assert _VLLM_PHONE in str(getattr(client_hit, "prompt_text"))
    assert _VLLM_PHONE not in logged_hit
    assert "prompt_token_ids" not in logged_hit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "writer_params",
    [lambda key: {"cache_key": key}, lambda key: {"litellm_params": {"preset_cache_key": key}}],
    ids=["caller-cache-key", "caller-preset-cache-key"],
)
async def test_a_plain_cache_hit_drops_vllm_prompt_fields_another_prompt_stored_under_its_hashed_key(
    monkeypatch: pytest.MonkeyPatch, writer_params: Callable[[str], Mapping[str, object]]
) -> None:
    reader_prompt: Final = "Name one primary color"
    reader_key: Final = Cache(type=LiteLLMCacheType.LOCAL).get_cache_key(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        messages=[{"role": "user", "content": reader_prompt}],
        extra_body={"return_token_ids": True},
    )

    logged_hit, _ = await _log_a_vllm_cache_hit(
        monkeypatch,
        Cache(type=LiteLLMCacheType.LOCAL),
        (f"My phone is {_VLLM_PHONE}", reader_prompt),
        writer_params(reader_key),
        hit_params={},
    )

    assert _VLLM_PHONE not in logged_hit
    assert "prompt_token_ids" not in logged_hit


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("masks", [True, False])
async def test_a_logging_only_guardrail_drops_the_vllm_prompt_fields_on_each_text_completion_choice_only_when_it_masks(
    is_async: bool, masks: bool
) -> None:
    logged_kwargs, logged_response, client_response = await _log_vllm_response_through_a_logging_only_guardrail(
        is_async, False, masks, {"role": "user", "content": f"My phone is {_VLLM_PHONE}"}, text_completion=True
    )

    assert (_VLLM_PHONE in json.dumps(logged_response, default=str)) is not masks
    assert (_VLLM_PHONE in json.dumps(logged_kwargs["standard_logging_object"]["response"], default=str)) is not masks
    assert client_response.choices[0].model_dump(include=set(_VLLM_PROMPT_FIELDS)) == dict(_VLLM_PROMPT_FIELDS)


def _logged_contents(kwargs: Mapping[str, object]) -> tuple[object, ...]:
    messages: Final = TypeAdapter(list[Mapping[str, object]]).validate_python(kwargs["messages"])
    return tuple(message["content"] for message in messages)


def _with_hash_result(
    kwargs: Mapping[str, object], marker: str
) -> dict[str, object]:  # mutable-ok: CustomLogger requires a dictionary return value
    payload: Final = TypeAdapter(dict[str, object]).validate_python(kwargs["standard_logging_object"])
    metadata: Final = TypeAdapter(dict[str, object]).validate_python(payload["metadata"])
    return {
        **kwargs,
        "standard_logging_object": {
            **payload,
            "metadata": {**metadata, "spend_logs_metadata": {"prefix_block_hashes": marker}},
        },
    }


def _spend_logs_metadata(standard_logging_object: object) -> object:
    payload: Final = TypeAdapter(dict[str, object]).validate_python(standard_logging_object)
    return TypeAdapter(dict[str, object]).validate_python(payload["metadata"]).get("spend_logs_metadata")


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_a_callback_that_reads_messages_before_masking_sees_them_before_a_logging_only_guardrail_masks_them(
    is_async: bool,
) -> None:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import GuardrailEventHooks

    read_before_masking: Final[asyncio.Queue[tuple[object, ...]]] = asyncio.Queue()
    logged: Final[asyncio.Queue[tuple[object, ...]]] = asyncio.Queue()

    class MaskingGuardrail(CustomGuardrail):
        def logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            for message in TypeAdapter(list[object]).validate_python(kwargs["messages"]):
                if isinstance(message, dict):
                    message["content"] = "<MASKED>"
            return kwargs, result

        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            return self.logging_hook(kwargs, result, call_type)

    class ReadsBeforeMasking(CustomLogger):
        def reads_messages_before_masking(self, call_type: str) -> bool:
            return True

        def logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            read_before_masking.put_nowait(_logged_contents(kwargs))
            return kwargs, result

        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            return self.logging_hook(kwargs, result, call_type)

    class RecordingLogger(CustomLogger):
        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            logged.put_nowait(_logged_contents(kwargs))

        async def async_log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            logged.put_nowait(_logged_contents(kwargs))

    callbacks: Final[list[str | Callable[..., object] | CustomLogger]] = [
        MaskingGuardrail(guardrail_name="mask", default_on=True, event_hook=GuardrailEventHooks.logging_only),
        ReadsBeforeMasking(),
        RecordingLogger(),
    ]
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "my email is jane.doe@example.com"}],
        stream=False,
        call_type="acompletion" if is_async else "completion",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="reads-before-masking",
        function_id="reads-before-masking",
        dynamic_success_callbacks=None if is_async else callbacks,
        dynamic_async_success_callbacks=callbacks if is_async else None,
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": is_async}, optional_params={})
    response: Final = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "index": 0}]
    )
    if is_async:
        await logging_obj.async_success_handler(result=response)
    else:
        logging_obj.success_handler(result=response, cache_hit=False)

    assert read_before_masking.get_nowait() == ("my email is jane.doe@example.com",)
    assert logged.get_nowait() == ("<MASKED>",)


@pytest.mark.asyncio
@pytest.mark.parametrize("reads_before_masking", [False, True])
async def test_sync_callbacks_of_an_async_call_still_run_when_the_async_log_stops_before_its_logging_hooks(
    reads_before_masking: bool,
) -> None:
    from litellm.types.utils import LiteLLMBatch

    delivered: Final[queue.Queue[object]] = queue.Queue()

    class ReadsBeforeMasking(CustomLogger):
        def reads_messages_before_masking(self, call_type: str) -> bool:
            return reads_before_masking

        async def async_log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            pass

    class SyncOnlyLogger(CustomLogger):
        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            delivered.put_nowait(response_obj)

    start: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[],
        stream=False,
        call_type="aretrieve_batch",
        start_time=start,
        litellm_call_id="ignored-batch-poll",
        function_id="ignored-batch-poll",
        dynamic_success_callbacks=[SyncOnlyLogger()],
        dynamic_async_success_callbacks=[ReadsBeforeMasking()],
    )
    logging_obj.update_environment_variables(
        litellm_params={"litellm_metadata": {"batch_ignore_default_logging": True}}, optional_params={}
    )
    poll: Final = LiteLLMBatch(
        id="batch_poll",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-in",
        object="batch",
        status="in_progress",
    )
    logging_obj.handle_sync_success_callbacks_for_async_calls(result=poll, start_time=start, end_time=start)
    await logging_obj.async_success_handler(result=poll, start_time=start, end_time=start)

    assert await asyncio.to_thread(delivered.get, timeout=10) is poll


@pytest.mark.asyncio
async def test_a_held_sync_log_still_reaches_sync_callbacks_once_the_logging_executor_has_shut_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    delivered: Final[queue.Queue[Mapping[str, object]]] = queue.Queue()
    async_logs: Final[queue.Queue[tuple[str, Mapping[str, object]]]] = queue.Queue()

    class ReadsBeforeMasking(CustomLogger):
        def reads_messages_before_masking(self, call_type: str) -> bool:
            return True

        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            return _with_hash_result(kwargs, "prepared"), result

        async def async_log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            payload: Final = TypeAdapter(dict[str, object]).validate_python(kwargs["standard_logging_object"])
            metadata: Final = TypeAdapter(dict[str, object]).validate_python(payload["metadata"])
            async_logs.put_nowait((trace_id_var.get(), metadata))

    class SyncOnlyLogger(CustomLogger):
        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            payload: Final = TypeAdapter(dict[str, object]).validate_python(kwargs["standard_logging_object"])
            metadata: Final = payload["metadata"]
            assert isinstance(metadata, dict)
            metadata["written_by_sync_logger"] = True  # mutable-ok: a sync logger editing its payload in place
            delivered.put_nowait(kwargs)

    stopped: Final = ThreadPoolExecutor(max_workers=1)
    stopped.shutdown()
    monkeypatch.setattr(litellm_logging, "executor", stopped)
    start: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="executor-shut-down",
        function_id="executor-shut-down",
        dynamic_success_callbacks=[SyncOnlyLogger()],
        dynamic_async_success_callbacks=[ReadsBeforeMasking()],
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    response: Final = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "index": 0}]
    )

    request_trace: Final = trace_id_var.set("the-request")
    try:
        logging_obj.handle_sync_success_callbacks_for_async_calls(result=response, start_time=start, end_time=start)
        await logging_obj.async_success_handler(result=response, start_time=start, end_time=start)
    finally:
        trace_id_var.reset(request_trace)

    assert _spend_logs_metadata(delivered.get_nowait()["standard_logging_object"]) == {
        "prefix_block_hashes": "prepared"
    }
    assert delivered.empty()
    trace_seen_by_async_log, async_metadata = async_logs.get_nowait()
    assert trace_seen_by_async_log == "the-request"
    assert "written_by_sync_logger" not in async_metadata


@pytest.mark.asyncio
async def test_a_held_sync_log_and_the_async_log_both_arrive_when_request_metadata_cannot_be_deep_copied() -> None:
    delivered: Final[queue.Queue[Mapping[str, object]]] = queue.Queue()
    async_logged: Final[queue.Queue[Mapping[str, object]]] = queue.Queue()

    class ReadsBeforeMasking(CustomLogger):
        def reads_messages_before_masking(self, call_type: str) -> bool:
            return True

        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            return _with_hash_result(kwargs, "prepared"), result

        async def async_log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            async_logged.put_nowait(kwargs)

    class SyncOnlyLogger(CustomLogger):
        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            delivered.put_nowait(kwargs)

    start: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="uncopyable-metadata",
        function_id="uncopyable-metadata",
        dynamic_success_callbacks=[SyncOnlyLogger()],
        dynamic_async_success_callbacks=[ReadsBeforeMasking()],
    )
    logging_obj.update_environment_variables(
        litellm_params={"acompletion": True, "metadata": {"requester_metadata": {"lock": threading.Lock()}}},
        optional_params={},
    )
    response: Final = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "index": 0}]
    )

    logging_obj.handle_sync_success_callbacks_for_async_calls(result=response, start_time=start, end_time=start)
    await logging_obj.async_success_handler(result=response, start_time=start, end_time=start)

    sync_kwargs: Final = await asyncio.to_thread(delivered.get, timeout=10)
    assert _spend_logs_metadata(sync_kwargs["standard_logging_object"]) == {"prefix_block_hashes": "prepared"}
    assert not async_logged.empty()


@pytest.mark.asyncio
async def test_a_held_sync_log_gets_the_async_hash_result_but_not_what_other_async_logging_hooks_added() -> None:
    delivered: Final[queue.Queue[Mapping[str, object]]] = queue.Queue()
    before_scan: Final[queue.Queue[object]] = queue.Queue()

    class ReadsBeforeMasking(CustomLogger):
        def reads_messages_before_masking(self, call_type: str) -> bool:
            return True

        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            return _with_hash_result(kwargs, "hashed"), result

    class AsyncScanner(CustomLogger):
        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            payload: Final = TypeAdapter(dict[str, object]).validate_python(kwargs["standard_logging_object"])
            before_scan.put_nowait(payload.get("guardrail_information"))
            scanned: Final = {**payload, "guardrail_information": [{"guardrail_name": "async-scanner"}]}
            return {**kwargs, "standard_logging_object": scanned}, result

    class SyncOnlyLogger(CustomLogger):
        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            delivered.put_nowait(TypeAdapter(dict[str, object]).validate_python(kwargs["standard_logging_object"]))

    start: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="held-log-after-async-hooks",
        function_id="held-log-after-async-hooks",
        dynamic_success_callbacks=[SyncOnlyLogger()],
        dynamic_async_success_callbacks=[AsyncScanner(), ReadsBeforeMasking()],
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    response: Final = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "index": 0}]
    )

    logging_obj.handle_sync_success_callbacks_for_async_calls(result=response, start_time=start, end_time=start)
    await logging_obj.async_success_handler(result=response, start_time=start, end_time=start)

    logged: Final = await asyncio.to_thread(delivered.get, timeout=10)
    assert _spend_logs_metadata(logged) == {"prefix_block_hashes": "hashed"}
    assert logged.get("guardrail_information") == before_scan.get_nowait()


@pytest.mark.asyncio
@pytest.mark.parametrize("outer_wrapper_logs_during_async_hooks", [False, True])
async def test_a_held_sync_log_keeps_the_inner_call_when_an_outer_wrapper_logs_the_same_call_again(
    outer_wrapper_logs_during_async_hooks: bool,
) -> None:
    delivered: Final[queue.Queue[tuple[object, object, object]]] = queue.Queue()
    before_scan: Final[queue.Queue[object]] = queue.Queue()
    inner_start: Final = datetime.datetime(2026, 1, 1, 0, 0, 1, tzinfo=datetime.timezone.utc)
    inner_end: Final = inner_start + datetime.timedelta(seconds=1)
    outer_start: Final = inner_start - datetime.timedelta(seconds=1)
    outer_end: Final = inner_end + datetime.timedelta(seconds=1)
    response: Final = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "index": 0}]
    )

    def log_from_outer_wrapper() -> None:
        logging_obj.handle_sync_success_callbacks_for_async_calls(
            result=response, start_time=outer_start, end_time=outer_end
        )

    class ReadsBeforeMasking(CustomLogger):
        def reads_messages_before_masking(self, call_type: str) -> bool:
            return True

        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            if outer_wrapper_logs_during_async_hooks:
                log_from_outer_wrapper()
            payload: Final = TypeAdapter(dict[str, object]).validate_python(kwargs["standard_logging_object"])
            before_scan.put_nowait(payload.get("guardrail_information"))
            scanned: Final = {**payload, "guardrail_information": [{"guardrail_name": "async-scanner"}]}
            return _with_hash_result({**kwargs, "standard_logging_object": scanned}, "hashed"), result

    class SyncOnlyLogger(CustomLogger):
        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            payload: Final = TypeAdapter(dict[str, object]).validate_python(kwargs["standard_logging_object"])
            delivered.put_nowait((start_time, end_time, payload.get("guardrail_information")))

    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=outer_start,
        litellm_call_id="held-log-nested-wrappers",
        function_id="held-log-nested-wrappers",
        dynamic_success_callbacks=[SyncOnlyLogger()],
        dynamic_async_success_callbacks=[ReadsBeforeMasking()],
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})

    logging_obj.handle_sync_success_callbacks_for_async_calls(
        result=response, start_time=inner_start, end_time=inner_end
    )
    if not outer_wrapper_logs_during_async_hooks:
        log_from_outer_wrapper()
    await logging_obj.async_success_handler(result=response, start_time=inner_start, end_time=inner_end)

    start_time, end_time, guardrail_information = await asyncio.to_thread(delivered.get, timeout=10)
    assert (start_time, end_time) == (inner_start, inner_end)
    assert guardrail_information == before_scan.get_nowait()


@pytest.mark.asyncio
async def test_a_held_sync_log_runs_its_logging_hooks_on_the_request_before_an_async_masking_hook_rewrote_it() -> None:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import GuardrailEventHooks

    hook_saw: Final[queue.Queue[tuple[tuple[object, ...], object]]] = queue.Queue()
    sync_logged: Final[queue.Queue[tuple[object, ...]]] = queue.Queue()

    def response_text(result: object) -> object:
        return ModelResponse.model_validate(result).choices[0].model_dump()["message"]["content"]

    class MaskingGuardrail(CustomGuardrail):
        def logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            for message in TypeAdapter(list[object]).validate_python(kwargs["messages"]):
                if isinstance(message, dict):
                    message["content"] = "<MASKED>"
            if isinstance(result, ModelResponse):
                result.choices[0].message.content = "<MASKED>"  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming choice
            return kwargs, result

        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            return self.logging_hook(kwargs, result, call_type)

    class ReadsBeforeMasking(CustomLogger):
        def reads_messages_before_masking(self, call_type: str) -> bool:
            return True

    class SyncHookLogger(CustomLogger):
        def logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            hook_saw.put_nowait((_logged_contents(kwargs), response_text(result)))
            return kwargs, result

        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            sync_logged.put_nowait(_logged_contents(kwargs))

    masking: Final = MaskingGuardrail(
        guardrail_name="mask", default_on=True, event_hook=GuardrailEventHooks.logging_only
    )
    start: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "my email is jane.doe@example.com"}],
        stream=False,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="sync-hook-before-mask",
        function_id="sync-hook-before-mask",
        dynamic_success_callbacks=[SyncHookLogger(), masking],
        dynamic_async_success_callbacks=[masking, ReadsBeforeMasking()],
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    response: Final = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "index": 0}]
    )

    logging_obj.handle_sync_success_callbacks_for_async_calls(result=response, start_time=start, end_time=start)
    await logging_obj.async_success_handler(result=response, start_time=start, end_time=start)

    assert await asyncio.to_thread(sync_logged.get, timeout=10) == ("<MASKED>",)
    assert hook_saw.get_nowait() == (("my email is jane.doe@example.com",), "ok")


_PHONE: Final = "(212) 555-0187"
_PROMPT_WITH_PHONE: Final = f"Repeat my phone number {_PHONE}"
_REPLY_WITH_PHONE: Final = f"Your phone number is {_PHONE}"
_STREAMED_REPLY_KEYS: Final = ("complete_streaming_response", "async_complete_streaming_response")


def _phone_masked(text: str) -> str:
    return text.replace(_PHONE, "<PHONE_NUMBER>")


def _chat_reply(content: str, logprobs: ChoiceLogprobs | None = None) -> ModelResponse:
    choice: Final = {"message": {"role": "assistant", "content": content}, "finish_reason": "stop", "index": 0}
    return ModelResponse(model="gpt-4o", choices=[choice if logprobs is None else {**choice, "logprobs": logprobs}])


def _reply_text(response: object) -> object:
    return ModelResponse.model_validate(response).choices[0].model_dump()["message"]["content"]


@dataclass(frozen=True, slots=True)
class _LoggedSuccess:
    kwargs: Mapping[str, object]
    response_obj: object

    @property
    def standard_logging_object(self) -> Mapping[str, object]:
        return TypeAdapter(dict[str, object]).validate_python(self.kwargs["standard_logging_object"])

    @property
    def streamed_reply_texts(self) -> tuple[object, ...]:
        return tuple(_reply_text(self.kwargs[key]) for key in _STREAMED_REPLY_KEYS if self.kwargs.get(key) is not None)


def _phone_masked_responses_reply(reply: ResponsesAPIResponse) -> ResponsesAPIResponse:
    return reply.model_copy(
        update={
            "output": [type(item).model_validate_json(_phone_masked(item.model_dump_json())) for item in reply.output]
        }
    )


def _phone_masked_result(result: object) -> object:
    if isinstance(result, ModelResponse):
        return ModelResponse(**json.loads(_phone_masked(result.model_dump_json())))
    if isinstance(result, ResponsesAPIResponse):
        return _phone_masked_responses_reply(result)
    if isinstance(result, ResponseCompletedEvent | ResponseIncompleteEvent):
        return result.model_copy(update={"response": _phone_masked_responses_reply(result.response)})
    if isinstance(result, dict):
        return json.loads(_phone_masked(json.dumps(result)))
    return result


def _phone_masking_guardrail(masks: bool) -> CustomLogger:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import GuardrailEventHooks

    class PhoneMaskingGuardrail(CustomGuardrail):
        def logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            if not masks:
                return {**kwargs, "scanned": True}, result
            return (
                {**kwargs, "messages": json.loads(_phone_masked(json.dumps(kwargs["messages"])))},
                _phone_masked_result(result),
            )

        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            return self.logging_hook(kwargs, result, call_type)

    return PhoneMaskingGuardrail(
        guardrail_name="mask-phone", default_on=True, event_hook=GuardrailEventHooks.logging_only
    )


def _logging_only_guardrail(
    hook: Callable[[dict[str, object], object], tuple[dict[str, object], object]],
) -> CustomLogger:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import GuardrailEventHooks

    class HookGuardrail(CustomGuardrail):
        def logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            return hook(kwargs, result)

        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            return hook(kwargs, result)

    return HookGuardrail(guardrail_name="hook", default_on=True, event_hook=GuardrailEventHooks.logging_only)


async def _log_through_a_phone_masking_guardrail(
    is_async: bool, stream: bool, masks: bool, reply: str = _REPLY_WITH_PHONE, served_reply: str | None = None
) -> tuple[_LoggedSuccess, ModelResponse]:
    return await _log_through_a_logging_only_guardrail(
        is_async, stream, _phone_masking_guardrail(masks), reply=reply, served_reply=served_reply
    )


async def _log_through_a_logging_only_guardrail(
    is_async: bool,
    stream: bool,
    guardrail: CustomLogger,
    reply: str = _REPLY_WITH_PHONE,
    served_reply: str | None = None,
    prompt_content: object = _PROMPT_WITH_PHONE,
    reply_logprobs: ChoiceLogprobs | None = None,
) -> tuple[_LoggedSuccess, ModelResponse]:
    from litellm.litellm_core_utils.served_output_texts import record_served_output_texts, served_output_texts

    logged: Final[list[_LoggedSuccess]] = []

    class RecordingLogger(CustomLogger):
        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            logged.append(_LoggedSuccess(kwargs, response_obj))

        async def async_log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            logged.append(_LoggedSuccess(kwargs, response_obj))

    callbacks: Final[list[str | Callable[..., object] | CustomLogger]] = [guardrail, RecordingLogger()]
    client_response: Final = _chat_reply(reply, reply_logprobs)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt_content}],
        stream=stream,
        call_type="acompletion" if is_async else "completion",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="logging-only-masking",
        function_id="logging-only-masking",
        dynamic_success_callbacks=None if is_async else callbacks,
        dynamic_async_success_callbacks=callbacks if is_async else None,
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": is_async}, optional_params={})
    record_served_output_texts(
        logging_obj.model_call_details,
        served_output_texts(_chat_reply(reply if served_reply is None else served_reply)),
    )

    if is_async:
        await logging_obj.async_success_handler(result=client_response)
    else:
        logging_obj.success_handler(result=client_response, cache_hit=False)

    assert len(logged) == 1
    return logged[0], client_response


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_logging_only_guardrail_that_masks_the_call_masks_the_standard_logging_payload_too(
    is_async: bool, stream: bool
) -> None:
    logged, client_response = await _log_through_a_phone_masking_guardrail(is_async, stream, masks=True)

    assert logged.standard_logging_object["messages"] == [
        {"role": "user", "content": _phone_masked(_PROMPT_WITH_PHONE)}
    ]
    assert _reply_text(logged.standard_logging_object["response"]) == _phone_masked(_REPLY_WITH_PHONE)
    assert logged.streamed_reply_texts == ((_phone_masked(_REPLY_WITH_PHONE),) if stream else ())
    assert _reply_text(logged.response_obj) == _phone_masked(_REPLY_WITH_PHONE)
    assert _reply_text(client_response) == _REPLY_WITH_PHONE


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("strip", [False, True])
async def test_a_logging_only_guardrail_that_masks_a_prompt_logs_its_image_only_without_strip_base64_files_from_logs(
    is_async: bool, strip: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    text: Final = {"type": "text", "text": _PROMPT_WITH_PHONE}
    image: Final = {"type": "image_url", "image_url": {"url": "https://example.com/scan.png"}}

    logged, _ = await _log_through_a_logging_only_guardrail(
        is_async, False, _phone_masking_guardrail(masks=True), prompt_content=[text, image]
    )

    masked_text: Final = {"type": "text", "text": _phone_masked(_PROMPT_WITH_PHONE)}
    assert logged.standard_logging_object["messages"] == [
        {"role": "user", "content": [masked_text] if strip else [masked_text, image]}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_logging_only_guardrail_that_masks_nothing_leaves_the_standard_logging_payload_as_built(
    is_async: bool, stream: bool
) -> None:
    served_reply: Final = "Your phone number is [rewritten by a post-call guardrail]"

    logged, _ = await _log_through_a_phone_masking_guardrail(is_async, stream, masks=False, served_reply=served_reply)

    assert logged.standard_logging_object["messages"] == [{"role": "user", "content": _PROMPT_WITH_PHONE}]
    assert _reply_text(logged.standard_logging_object["response"]) == served_reply


_REPLY_TOKENS_SPELLING_THE_PHONE: Final = ("Your phone number is ", "(212) 555", "-0187")


def _logged_logprob_tokens(response: object) -> object:
    logprobs: Final = ModelResponse.model_validate(response).choices[0].model_dump().get("logprobs")
    return None if logprobs is None else [entry["token"] for entry in logprobs["content"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("masks", [True, False])
async def test_a_logging_only_guardrail_logs_a_rebuilt_streams_logprobs_only_when_it_masks_none_of_the_reply(
    is_async: bool, masks: bool
) -> None:
    rebuilt_logprobs: Final = RebuiltStreamLogprobs(
        content=[
            {"token": token, "logprob": -0.1, "bytes": None, "top_logprobs": []}
            for token in _REPLY_TOKENS_SPELLING_THE_PHONE
        ]
    )

    logged, client_response = await _log_through_a_logging_only_guardrail(
        is_async, True, _phone_masking_guardrail(masks), reply_logprobs=rebuilt_logprobs
    )

    expected: Final = None if masks else list(_REPLY_TOKENS_SPELLING_THE_PHONE)
    assert _logged_logprob_tokens(logged.response_obj) == expected
    assert _logged_logprob_tokens(logged.standard_logging_object["response"]) == expected
    assert client_response.choices[0].logprobs is rebuilt_logprobs


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_logging_only_guardrail_masks_the_reply_a_post_call_guardrail_already_rewrote_for_the_caller(
    is_async: bool, stream: bool
) -> None:
    raw_reply: Final = f"{_REPLY_WITH_PHONE}, card 4111 1111 1111 1111"
    served_reply: Final = f"{_REPLY_WITH_PHONE}, card <CREDIT_CARD>"

    logged, client_response = await _log_through_a_phone_masking_guardrail(
        is_async, stream, masks=True, reply=raw_reply, served_reply=served_reply
    )

    assert _reply_text(logged.standard_logging_object["response"]) == _phone_masked(served_reply)
    assert _reply_text(client_response) == raw_reply


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_logging_only_guardrail_with_nothing_left_to_mask_logs_the_reply_a_post_call_guardrail_masked(
    is_async: bool, stream: bool
) -> None:
    served_reply: Final = _phone_masked(_REPLY_WITH_PHONE)

    logged, client_response = await _log_through_a_phone_masking_guardrail(
        is_async, stream, masks=True, reply=_REPLY_WITH_PHONE, served_reply=served_reply
    )

    assert _reply_text(logged.response_obj) == served_reply
    assert logged.streamed_reply_texts == ((served_reply,) if stream else ())
    assert _reply_text(logged.standard_logging_object["response"]) == served_reply
    assert _reply_text(client_response) == _REPLY_WITH_PHONE


@pytest.mark.asyncio
async def test_sync_callbacks_of_an_async_call_log_what_an_async_logging_only_guardrail_masked() -> None:
    from litellm.litellm_core_utils.served_output_texts import record_served_output_texts, served_output_texts

    sync_logged: Final[queue.Queue[_LoggedSuccess]] = queue.Queue()

    class SyncOnlyLogger(CustomLogger):
        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            sync_logged.put_nowait(_LoggedSuccess(kwargs, response_obj))

    start: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": _PROMPT_WITH_PHONE}],
        stream=False,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="sync-callbacks-after-async-mask",
        function_id="sync-callbacks-after-async-mask",
        dynamic_success_callbacks=[SyncOnlyLogger()],
        dynamic_async_success_callbacks=[_phone_masking_guardrail(masks=True)],
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    record_served_output_texts(logging_obj.model_call_details, served_output_texts(_chat_reply(_REPLY_WITH_PHONE)))

    await logging_obj.async_success_handler(result=_chat_reply(_REPLY_WITH_PHONE), start_time=start, end_time=start)

    logged: Final = await asyncio.to_thread(sync_logged.get, timeout=10)
    assert logged.standard_logging_object["messages"] == [
        {"role": "user", "content": _phone_masked(_PROMPT_WITH_PHONE)}
    ]
    assert _reply_text(logged.standard_logging_object["response"]) == _phone_masked(_REPLY_WITH_PHONE)


@pytest.mark.asyncio
async def test_the_s3_callback_of_a_stream_logs_the_served_reply_a_logging_only_guardrail_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A post_call guardrail rewrote the reply the caller got, so that rewritten reply is what the handler that runs
    after the logging_only guardrail logs, with the guardrail's masking on top."""
    import litellm.litellm_core_utils.litellm_logging as logging_module
    from litellm.litellm_core_utils.served_output_texts import record_served_output_texts, served_output_texts

    import boto3

    from litellm.integrations.s3 import S3Logger

    stored_bodies: Final[queue.Queue[str]] = queue.Queue()

    class FakeS3Client:
        def put_object(self, **put: object) -> Mapping[str, object]:
            stored_bodies.put_nowait(TypeAdapter(str).validate_python(put["Body"]))
            return {}

    monkeypatch.setattr(boto3, "client", lambda *_args, **_kwargs: FakeS3Client())
    monkeypatch.setattr(litellm, "s3_callback_params", {"s3_bucket_name": "logs"})
    monkeypatch.setattr(logging_module, "s3Logger", S3Logger())
    served_reply: Final = f"{_REPLY_WITH_PHONE} as served"
    start: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": _PROMPT_WITH_PHONE}],
        stream=True,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="s3-after-mask-of-served-stream",
        function_id="s3-after-mask-of-served-stream",
        dynamic_success_callbacks=["s3"],
        dynamic_async_success_callbacks=[_phone_masking_guardrail(masks=True)],
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    record_served_output_texts(logging_obj.model_call_details, served_output_texts(_chat_reply(served_reply)))

    await logging_obj.dispatch_success_handlers(_chat_reply(_REPLY_WITH_PHONE), start_time=start, end_time=start)

    stored: Final = TypeAdapter(dict[str, object]).validate_json(await asyncio.to_thread(stored_bodies.get, timeout=10))
    assert _reply_text(stored["response"]) == _phone_masked(served_reply)


@pytest.mark.asyncio
async def test_a_held_sync_log_logs_what_its_logging_only_guardrail_masked_in_the_standard_logging_payload() -> None:
    sync_logged: Final[queue.Queue[_LoggedSuccess]] = queue.Queue()

    class ReadsBeforeMasking(CustomLogger):
        def reads_messages_before_masking(self, call_type: str) -> bool:
            return True

    class SyncOnlyLogger(CustomLogger):
        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            sync_logged.put_nowait(_LoggedSuccess(kwargs, response_obj))

    masking: Final = _phone_masking_guardrail(masks=True)
    start: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": _PROMPT_WITH_PHONE}],
        stream=False,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="held-sync-log-masked",
        function_id="held-sync-log-masked",
        dynamic_success_callbacks=[SyncOnlyLogger(), masking],
        dynamic_async_success_callbacks=[masking, ReadsBeforeMasking()],
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    client_response: Final = _chat_reply(_REPLY_WITH_PHONE)

    logging_obj.handle_sync_success_callbacks_for_async_calls(result=client_response, start_time=start, end_time=start)
    await logging_obj.async_success_handler(result=client_response, start_time=start, end_time=start)

    logged: Final = await asyncio.to_thread(sync_logged.get, timeout=10)
    assert logged.standard_logging_object["messages"] == [
        {"role": "user", "content": _phone_masked(_PROMPT_WITH_PHONE)}
    ]
    assert _reply_text(logged.standard_logging_object["response"]) == _phone_masked(_REPLY_WITH_PHONE)
    assert _reply_text(client_response) == _REPLY_WITH_PHONE


@pytest.mark.asyncio
async def test_a_logging_only_guardrail_that_masks_a_responses_api_reply_keeps_the_usage_the_payload_logs() -> None:
    async def logged_response(masks: bool) -> Mapping[str, object]:
        logged: Final[queue.Queue[_LoggedSuccess]] = queue.Queue()

        class RecordingLogger(CustomLogger):
            async def async_log_success_event(
                self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
            ) -> None:
                logged.put_nowait(_LoggedSuccess(kwargs, response_obj))

        logging_obj: Final = LitellmLogging(
            model="gpt-4o",
            messages=[{"role": "user", "content": _PROMPT_WITH_PHONE}],
            stream=False,
            call_type="aresponses",
            start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
            litellm_call_id="responses-masking",
            function_id="responses-masking",
            dynamic_async_success_callbacks=[_phone_masking_guardrail(masks), RecordingLogger()],
        )
        logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
        await logging_obj.async_success_handler(result=_responses_api_response_with_text(_REPLY_WITH_PHONE))
        return TypeAdapter(dict[str, object]).validate_python(logged.get_nowait().standard_logging_object["response"])

    masked: Final = await logged_response(masks=True)
    unmasked: Final = await logged_response(masks=False)

    assert _PHONE not in json.dumps(masked)
    assert _phone_masked(_REPLY_WITH_PHONE) in json.dumps(masked)
    assert masked["usage"] == unmasked["usage"]


_RESPONSES_TERMINAL_EVENTS: Final = pytest.mark.parametrize(
    "event_class, event_type",
    [(ResponseCompletedEvent, "response.completed"), (ResponseIncompleteEvent, "response.incomplete")],
)


def _responses_terminal_event(
    event_class: type[ResponseCompletedEvent | ResponseIncompleteEvent], event_type: str
) -> ResponseCompletedEvent | ResponseIncompleteEvent:
    return event_class.model_validate(
        {"type": event_type, "response": _responses_api_response_with_text(_REPLY_WITH_PHONE)}
    )


def _responses_reply_text(reply: object) -> str:
    assert isinstance(reply, ResponsesAPIResponse), reply
    return reply.output_text


@dataclass(frozen=True, slots=True)
class _LoggedResponsesStream:
    logged: _LoggedSuccess
    later_hook_saw: tuple[object, ...]

    @property
    def streamed_reply_texts(self) -> tuple[str, ...]:
        return tuple(
            _responses_reply_text(self.logged.kwargs[key])
            for key in _STREAMED_REPLY_KEYS
            if self.logged.kwargs.get(key) is not None
        )


async def _log_a_streamed_responses_reply(
    is_async: bool,
    guardrail: CustomLogger,
    event: ResponseCompletedEvent | ResponseIncompleteEvent,
    served_as_chat: bool = False,
) -> _LoggedResponsesStream:
    logged: Final[list[_LoggedSuccess]] = []
    later_hook_saw: Final[list[object]] = []

    class RecordingLogger(CustomLogger):
        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            logged.append(_LoggedSuccess(kwargs, response_obj))

        async def async_log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            logged.append(_LoggedSuccess(kwargs, response_obj))

    class LaterLoggingHook(CustomLogger):
        def logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            later_hook_saw.append(result)
            return kwargs, result

        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            return self.logging_hook(kwargs, result, call_type)

    callbacks: Final[list[str | Callable[..., object] | CustomLogger]] = [
        guardrail,
        LaterLoggingHook(),
        RecordingLogger(),
    ]
    async_call_type, sync_call_type = ("acompletion", "completion") if served_as_chat else ("aresponses", "responses")
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": _PROMPT_WITH_PHONE}],
        stream=True,
        call_type=async_call_type if is_async else sync_call_type,
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="streamed-responses-masking",
        function_id="streamed-responses-masking",
        dynamic_success_callbacks=None if is_async else callbacks,
        dynamic_async_success_callbacks=callbacks if is_async else None,
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": is_async}, optional_params={})
    if served_as_chat:
        logging_obj.record_bridged_chat_request({"stream": True}, {})

    if is_async:
        await logging_obj.async_success_handler(result=event)
    else:
        logging_obj.success_handler(result=event, cache_hit=False)

    assert len(logged) == 1
    return _LoggedResponsesStream(logged[0], tuple(later_hook_saw))


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@_RESPONSES_TERMINAL_EVENTS
async def test_a_logging_only_guardrail_masks_a_streamed_responses_api_reply_and_hands_on_its_terminal_event_masked(
    is_async: bool, event_class: type[ResponseCompletedEvent | ResponseIncompleteEvent], event_type: str
) -> None:
    event: Final = _responses_terminal_event(event_class, event_type)

    stream: Final = await _log_a_streamed_responses_reply(is_async, _phone_masking_guardrail(masks=True), event)

    logged_response: Final = json.dumps(stream.logged.standard_logging_object["response"])
    assert _PHONE not in logged_response
    assert _phone_masked(_REPLY_WITH_PHONE) in logged_response
    assert stream.streamed_reply_texts == (_phone_masked(_REPLY_WITH_PHONE),)
    assert _responses_reply_text(stream.logged.response_obj) == _phone_masked(_REPLY_WITH_PHONE)
    (handed_on,) = stream.later_hook_saw
    assert type(handed_on) is event_class
    assert isinstance(handed_on, event_class)
    assert handed_on.response.output_text == _phone_masked(_REPLY_WITH_PHONE)
    assert event.response.output_text == _REPLY_WITH_PHONE


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_a_logging_only_guardrail_that_masks_the_terminal_event_masks_a_chat_stream_served_by_the_responses_api(
    is_async: bool,
) -> None:
    event: Final = _responses_terminal_event(ResponseCompletedEvent, "response.completed")

    stream: Final = await _log_a_streamed_responses_reply(
        is_async, _phone_masking_guardrail(masks=True), event, served_as_chat=True
    )

    assert _reply_text(stream.logged.standard_logging_object["response"]) == _phone_masked(_REPLY_WITH_PHONE)
    assert stream.logged.streamed_reply_texts == (_phone_masked(_REPLY_WITH_PHONE),)
    assert _reply_text(stream.logged.response_obj) == _phone_masked(_REPLY_WITH_PHONE)
    assert event.response.output_text == _REPLY_WITH_PHONE


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@_RESPONSES_TERMINAL_EVENTS
async def test_a_logging_only_guardrail_that_masks_nothing_hands_on_the_streamed_responses_api_terminal_event_itself(
    is_async: bool, event_class: type[ResponseCompletedEvent | ResponseIncompleteEvent], event_type: str
) -> None:
    event: Final = _responses_terminal_event(event_class, event_type)

    stream: Final = await _log_a_streamed_responses_reply(is_async, _phone_masking_guardrail(masks=False), event)

    (handed_on,) = stream.later_hook_saw
    assert handed_on is event
    assert stream.streamed_reply_texts == (_REPLY_WITH_PHONE,)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@_RESPONSES_TERMINAL_EVENTS
async def test_a_logging_only_guardrail_hook_gets_the_streamed_responses_api_terminal_event_not_the_reply_inside_it(
    is_async: bool, event_class: type[ResponseCompletedEvent | ResponseIncompleteEvent], event_type: str
) -> None:
    received: Final[list[object]] = []
    event: Final = _responses_terminal_event(event_class, event_type)

    def records_the_reply(
        kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
        result: object,
    ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
        received.append(result)
        return kwargs, result

    await _log_a_streamed_responses_reply(is_async, _logging_only_guardrail(records_the_reply), event)

    (hook_input,) = received
    assert type(hook_input) is event_class
    assert hook_input == event


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_a_logging_only_guardrail_that_returns_an_equal_copy_of_a_streamed_responses_api_event_hands_on_the_event(
    is_async: bool,
) -> None:
    event: Final = _responses_terminal_event(ResponseCompletedEvent, "response.completed")

    stream: Final = await _log_a_streamed_responses_reply(
        is_async, _logging_only_guardrail(lambda kwargs, result: (kwargs, copy.deepcopy(result))), event
    )

    (handed_on,) = stream.later_hook_saw
    assert handed_on is event
    assert stream.streamed_reply_texts == (_REPLY_WITH_PHONE,)


@pytest.mark.asyncio
@pytest.mark.parametrize("masks, action", [(True, "masked"), (False, "passed")])
async def test_guardrail_action_metrics_count_a_streamed_responses_api_reply_as_masked_only_when_the_guardrail_masked_it(
    monkeypatch: pytest.MonkeyPatch, masks: bool, action: str
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger

    recorded: Final[list[tuple[str, str, str]]] = []

    class GuardrailActionRecorder(PrometheusLogger):
        @property
        def guardrail_action_metrics_enabled(self) -> bool:
            return True

        @property
        def guardrail_action_pattern_enabled(self) -> bool:
            return False

        def record_guardrail_action_metrics(
            self,
            guardrail_name: str,
            action: str,
            patterns: Sequence[str] = (),
            team_alias: str = "",
            api_key_alias: str = "",
            hook_type: str = "",
        ) -> None:
            recorded.append((guardrail_name, hook_type, action))

    monkeypatch.setattr(litellm, "callbacks", [GuardrailActionRecorder.__new__(GuardrailActionRecorder)])

    await _log_a_streamed_responses_reply(
        True, _phone_masking_guardrail(masks), _responses_terminal_event(ResponseCompletedEvent, "response.completed")
    )

    assert recorded == [("mask-phone", "logging_only", action)]


class _Unencodable:
    pass


@pytest.mark.asyncio
async def test_a_logging_only_guardrail_that_masks_a_reply_holding_a_value_json_cannot_encode_logs_the_masked_reply() -> (
    None
):
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import GuardrailEventHooks

    logged: Final[list[_LoggedSuccess]] = []

    class RecordingLogger(CustomLogger):
        async def async_log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            logged.append(_LoggedSuccess(kwargs, response_obj))

    class ReplyMaskingGuardrail(CustomGuardrail):
        async def async_logging_hook(
            self,
            kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
            result: object,
            call_type: str,
        ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
            assert isinstance(result, ModelResponse), result
            return kwargs, result.model_copy(update={"choices": _chat_reply(_phone_masked(_REPLY_WITH_PHONE)).choices})

    client_response: Final = ModelResponse(
        model="gpt-4o",
        choices=[{"message": {"role": "assistant", "content": _REPLY_WITH_PHONE}, "finish_reason": "stop", "index": 0}],
        provider_handle=_Unencodable(),
    )
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": _PROMPT_WITH_PHONE}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="unencodable-reply-masking",
        function_id="unencodable-reply-masking",
        dynamic_async_success_callbacks=[
            ReplyMaskingGuardrail(
                guardrail_name="mask-reply", default_on=True, event_hook=GuardrailEventHooks.logging_only
            ),
            RecordingLogger(),
        ],
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})

    await logging_obj.async_success_handler(result=client_response)

    (success,) = logged
    assert _reply_text(success.standard_logging_object["response"]) == _phone_masked(_REPLY_WITH_PHONE)
    assert _reply_text(client_response) == _REPLY_WITH_PHONE


@pytest.mark.asyncio
async def test_a_stream_reply_the_logger_cannot_assemble_leaves_the_assembled_reply_logged_and_passes_the_masked_one_on() -> (
    None
):
    from litellm.litellm_core_utils.litellm_logging import _LogHookRun

    assembled: Final = _chat_reply(_REPLY_WITH_PHONE)
    built: Final = {"messages": [{"role": "user", "content": "hi"}], "response": assembled.model_dump()}
    event: Final = {"type": "response.output_text.done", "text": _REPLY_WITH_PHONE}
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="unassembled-stream-reply",
        function_id="unassembled-stream-reply",
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "async_complete_streaming_response": assembled,
        "standard_logging_object": built,
    }
    run: Final = _LogHookRun(details=logging_obj.model_call_details, result=event)

    await logging_obj._async_logging_hook(run, _phone_masking_guardrail(masks=True))

    assert run.result == {**event, "text": _phone_masked(_REPLY_WITH_PHONE)}
    assert run.details["async_complete_streaming_response"] is assembled
    assert run.details["standard_logging_object"] == built


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_a_logging_only_guardrail_that_rewrites_the_messages_into_its_own_type_logs_that_rewrite(
    is_async: bool,
) -> None:
    from litellm.litellm_core_utils.litellm_logging import _LogHookRun

    @dataclass(frozen=True, slots=True)
    class RedactedPrompt:
        text: str

    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": _PROMPT_WITH_PHONE}],
        stream=False,
        call_type="acompletion" if is_async else "completion",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="messages-rewritten-into-a-custom-type",
        function_id="messages-rewritten-into-a-custom-type",
    )
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "standard_logging_object": {"messages": [{"role": "user", "content": _PROMPT_WITH_PHONE}], "response": {}},
    }
    run: Final = _LogHookRun(details=logging_obj.model_call_details, result=_chat_reply("ok"))
    guardrail: Final = _logging_only_guardrail(
        lambda kwargs, result: ({**kwargs, "messages": RedactedPrompt(_phone_masked(_PROMPT_WITH_PHONE))}, result)
    )

    hooked: Final = (
        await logging_obj._async_logging_hook_run(run, guardrail)
        if is_async
        else logging_obj._sync_logging_hook_run(run, guardrail)
    )

    assert hooked is not None
    assert TypeAdapter(dict[str, object]).validate_python(hooked.details["standard_logging_object"])["messages"] == (
        RedactedPrompt(_phone_masked(_PROMPT_WITH_PHONE))
    )


def _masks_the_prompt_in_place(
    kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
    result: object,
) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
    messages: Final = kwargs["messages"]
    assert isinstance(messages, list)
    messages[0]["content"] = _phone_masked(_PROMPT_WITH_PHONE)
    return kwargs, result


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_logging_only_guardrail_that_masks_the_messages_in_place_masks_the_logged_messages(
    is_async: bool, stream: bool
) -> None:
    logged, _ = await _log_through_a_logging_only_guardrail(
        is_async, stream, _logging_only_guardrail(_masks_the_prompt_in_place)
    )

    assert logged.standard_logging_object["messages"] == [
        {"role": "user", "content": _phone_masked(_PROMPT_WITH_PHONE)}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_a_logging_only_guardrail_that_returns_an_equal_copy_of_the_reply_logs_the_original_reply(
    is_async: bool,
) -> None:
    logged, client_response = await _log_through_a_logging_only_guardrail(
        is_async, False, _logging_only_guardrail(lambda kwargs, result: (kwargs, copy.deepcopy(result)))
    )

    assert logged.response_obj is client_response
    assert _reply_text(logged.standard_logging_object["response"]) == _REPLY_WITH_PHONE


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_a_logging_only_guardrail_that_changes_nothing_never_serializes_the_prompt_or_the_reply(
    is_async: bool,
) -> None:
    from pydantic import model_serializer

    from litellm.litellm_core_utils.litellm_logging import _LogHookRun

    serialized: Final[list[str]] = []

    class SerializationCountingImage(BaseModel):
        url: str

        @model_serializer
        def counted(self) -> dict[str, str]:
            serialized.append(type(self).__name__)
            return {"url": self.url}

    image: Final = SerializationCountingImage(url=f"data:image/png;base64,{'A' * 4 * 1024 * 1024}")
    reply: Final = ModelResponse(
        model="gpt-4o",
        choices=[{"message": {"role": "assistant", "content": "a cat"}, "finish_reason": "stop", "index": 0}],
        provider_image=image,
    )
    built: Final = {"messages": [], "response": {}}
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion" if is_async else "completion",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="unchanged-content-not-serialized",
        function_id="unchanged-content-not-serialized",
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": is_async}, optional_params={})
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": image}]}],
        "standard_logging_object": built,
    }
    run: Final = _LogHookRun(details=logging_obj.model_call_details, result=reply)
    guardrail: Final = _logging_only_guardrail(lambda kwargs, result: (kwargs, result))

    hooked: Final = (
        await logging_obj._async_logging_hook_run(run, guardrail)
        if is_async
        else logging_obj._sync_logging_hook_run(run, guardrail)
    )

    assert serialized == []
    assert hooked is not None
    assert hooked.result is reply
    assert hooked.details["standard_logging_object"] == built


def test_get_user_agent_tags():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    tags = StandardLoggingPayloadSetup._get_user_agent_tags(
        proxy_server_request={
            "headers": {
                "user-agent": "litellm/0.1.0",
            }
        }
    )

    assert "User-Agent: litellm" in tags
    assert "User-Agent: litellm/0.1.0" in tags


def test_get_request_tags():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    tags = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params={"metadata": {"tags": ["test-tag"]}},
        proxy_server_request={
            "headers": {
                "user-agent": "litellm/0.1.0",
            }
        },
    )

    assert "test-tag" in tags
    assert "User-Agent: litellm" in tags
    assert "User-Agent: litellm/0.1.0" in tags


def test_get_request_tags_preserves_non_string_metadata_tags():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    tags = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params={"metadata": {"tags": [7]}},
        proxy_server_request={},
    )

    assert 7 in tags


def test_get_request_tags_from_metadata_and_litellm_metadata():
    """
    Test that _get_request_tags correctly picks tags from both 'metadata' and 'litellm_metadata'.

    Scenarios tested:
    1. Tags in metadata only
    2. Tags in litellm_metadata only
    3. Tags in both (metadata should take priority)
    4. No tags in either
    5. None values for metadata/litellm_metadata
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Test case 1: Tags in metadata only
    tags = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params={"metadata": {"tags": ["metadata-tag-1", "metadata-tag-2"]}},
        proxy_server_request={},
    )
    assert "metadata-tag-1" in tags
    assert "metadata-tag-2" in tags
    assert len([t for t in tags if not t.startswith("User-Agent:")]) == 2

    # Test case 2: Tags in litellm_metadata only
    tags = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params={"litellm_metadata": {"tags": ["litellm-metadata-tag-1", "litellm-metadata-tag-2"]}},
        proxy_server_request={},
    )
    assert "litellm-metadata-tag-1" in tags
    assert "litellm-metadata-tag-2" in tags
    assert len([t for t in tags if not t.startswith("User-Agent:")]) == 2

    # Test case 3: Tags in both - metadata should take priority
    tags = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params={
            "metadata": {"tags": ["metadata-tag"]},
            "litellm_metadata": {"tags": ["litellm-metadata-tag"]},
        },
        proxy_server_request={},
    )
    assert "metadata-tag" in tags
    assert "litellm-metadata-tag" not in tags
    assert len([t for t in tags if not t.startswith("User-Agent:")]) == 1

    # Test case 4: No tags in either
    tags = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params={"metadata": {}, "litellm_metadata": {}},
        proxy_server_request={},
    )
    assert len([t for t in tags if not t.startswith("User-Agent:")]) == 0

    # Test case 5: None values for metadata/litellm_metadata
    tags = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params={"metadata": None, "litellm_metadata": None},
        proxy_server_request={},
    )
    assert isinstance(tags, list)
    assert len([t for t in tags if not t.startswith("User-Agent:")]) == 0

    # Test case 6: Empty litellm_params
    tags = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params={},
        proxy_server_request={},
    )
    assert isinstance(tags, list)
    assert len([t for t in tags if not t.startswith("User-Agent:")]) == 0

    # Test case 7: Metadata tags combined with user-agent tags
    tags = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params={"metadata": {"tags": ["custom-tag"]}},
        proxy_server_request={
            "headers": {
                "user-agent": "litellm/1.0.0",
            }
        },
    )
    assert "custom-tag" in tags
    assert "User-Agent: litellm" in tags
    assert "User-Agent: litellm/1.0.0" in tags


@pytest.mark.parametrize("unusable_metadata_tags", [123, "tag", {"tag": True}, []])
def test_get_request_tags_falls_back_to_litellm_metadata_when_metadata_tags_are_unusable(unusable_metadata_tags):
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    tags = StandardLoggingPayloadSetup._get_request_tags(
        litellm_params={
            "metadata": {"tags": unusable_metadata_tags},
            "litellm_metadata": {"tags": ["litellm-metadata-tag"]},
        },
        proxy_server_request={},
    )

    assert tags == ["litellm-metadata-tag"]


def test_get_request_tags_does_not_mutate_original_tags():
    """
    Test that _get_request_tags does not mutate the original tags list in metadata.

    This is a regression test for a bug where calling _get_request_tags multiple times
    would cause User-Agent tags to be duplicated because the function was mutating
    the original tags list instead of creating a copy.
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Create metadata with original tags
    original_tags = ["custom-tag-1", "custom-tag-2"]
    metadata = {"tags": original_tags}
    litellm_params = {"metadata": metadata}
    proxy_server_request = {
        "headers": {
            "user-agent": "AsyncOpenAI/Python 1.99.9",
        }
    }

    # Call _get_request_tags multiple times (simulating multiple callbacks)
    tags1 = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params=litellm_params,
        proxy_server_request=proxy_server_request,
    )
    tags2 = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params=litellm_params,
        proxy_server_request=proxy_server_request,
    )
    tags3 = StandardLoggingPayloadSetup.get_request_tags(
        litellm_params=litellm_params,
        proxy_server_request=proxy_server_request,
    )

    # Verify the original tags list was NOT mutated
    assert original_tags == [
        "custom-tag-1",
        "custom-tag-2",
    ], f"Original tags list was mutated: {original_tags}"
    assert metadata["tags"] == [
        "custom-tag-1",
        "custom-tag-2",
    ], f"metadata['tags'] was mutated: {metadata['tags']}"

    # Verify each returned list has exactly 2 User-Agent tags (not duplicated)
    user_agent_count_1 = len([t for t in tags1 if t.startswith("User-Agent:")])
    user_agent_count_2 = len([t for t in tags2 if t.startswith("User-Agent:")])
    user_agent_count_3 = len([t for t in tags3 if t.startswith("User-Agent:")])

    assert user_agent_count_1 == 2, f"Expected 2 User-Agent tags, got {user_agent_count_1}"
    assert user_agent_count_2 == 2, f"Expected 2 User-Agent tags, got {user_agent_count_2}"
    assert user_agent_count_3 == 2, f"Expected 2 User-Agent tags, got {user_agent_count_3}"

    # Verify all returned lists are independent (different objects)
    assert tags1 is not tags2
    assert tags2 is not tags3
    assert tags1 is not original_tags


def test_get_extra_header_tags():
    """Test the _get_extra_header_tags method with various scenarios."""
    import litellm
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Store original value to restore later
    original_extra_headers = getattr(litellm, "extra_spend_tag_headers", None)

    try:
        # Test case 1: No extra headers configured
        litellm.extra_spend_tag_headers = None
        result = StandardLoggingPayloadSetup._get_extra_header_tags(
            proxy_server_request={"headers": {"x-custom": "value"}}
        )
        assert result is None

        # Test case 2: Empty extra headers list
        litellm.extra_spend_tag_headers = []
        result = StandardLoggingPayloadSetup._get_extra_header_tags(
            proxy_server_request={"headers": {"x-custom": "value"}}
        )
        assert result is None

        # Test case 3: Extra headers configured but request has no headers dict
        litellm.extra_spend_tag_headers = ["x-custom", "x-tenant"]
        result = StandardLoggingPayloadSetup._get_extra_header_tags(proxy_server_request={"headers": "not-a-dict"})
        assert result is None

        # Test case 4: Extra headers configured but none match request headers
        litellm.extra_spend_tag_headers = ["x-custom", "x-tenant"]
        result = StandardLoggingPayloadSetup._get_extra_header_tags(
            proxy_server_request={
                "headers": {
                    "content-type": "application/json",
                    "authorization": "Bearer token",
                }
            }
        )
        assert result is None

        # Test case 5: Some extra headers match request headers
        litellm.extra_spend_tag_headers = ["x-custom", "x-tenant", "x-missing"]
        result = StandardLoggingPayloadSetup._get_extra_header_tags(
            proxy_server_request={
                "headers": {
                    "x-custom": "my-custom-value",
                    "x-tenant": "tenant-123",
                    "content-type": "application/json",
                }
            }
        )
        assert result is not None
        assert len(result) == 2
        assert "x-custom: my-custom-value" in result
        assert "x-tenant: tenant-123" in result
        assert "x-missing: " not in str(result)

        # Test case 6: All extra headers match request headers
        litellm.extra_spend_tag_headers = ["x-custom", "x-tenant"]
        result = StandardLoggingPayloadSetup._get_extra_header_tags(
            proxy_server_request={
                "headers": {
                    "x-custom": "my-custom-value",
                    "x-tenant": "tenant-123",
                    "content-type": "application/json",
                }
            }
        )
        assert result is not None
        assert len(result) == 2
        assert "x-custom: my-custom-value" in result
        assert "x-tenant: tenant-123" in result

        # Test case 7: Headers with empty values should not be included
        litellm.extra_spend_tag_headers = ["x-custom", "x-empty"]
        result = StandardLoggingPayloadSetup._get_extra_header_tags(
            proxy_server_request={"headers": {"x-custom": "my-value", "x-empty": ""}}
        )
        assert result is not None
        assert len(result) == 1
        assert "x-custom: my-value" in result
        assert "x-empty:" not in str(result)

    finally:
        # Restore original value
        if original_extra_headers is not None:
            litellm.extra_spend_tag_headers = original_extra_headers
        else:
            # Remove the attribute if it didn't exist before
            if hasattr(litellm, "extra_spend_tag_headers"):
                delattr(litellm, "extra_spend_tag_headers")


def test_get_extra_header_tags_matches_title_case_config_with_lowercase_request_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "extra_spend_tag_headers", ["X-Org-Id"], raising=False)

    assert StandardLoggingPayloadSetup._get_extra_header_tags(
        proxy_server_request={"headers": {"x-org-id": "org_1"}}
    ) == ["X-Org-Id: org_1"]


def test_get_extra_header_tags_matches_mixed_case_request_header_with_lowercase_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "extra_spend_tag_headers", ["x-customer-id"], raising=False)

    assert StandardLoggingPayloadSetup._get_extra_header_tags(
        proxy_server_request={"headers": {"X-Customer-Id": "v"}}
    ) == ["x-customer-id: v"]


def test_get_extra_header_tags_keeps_lowercase_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "extra_spend_tag_headers", ["x-customer-id"], raising=False)

    assert StandardLoggingPayloadSetup._get_extra_header_tags(
        proxy_server_request={"headers": {"x-customer-id": "v"}}
    ) == ["x-customer-id: v"]


def test_get_extra_header_tags_returns_none_for_absent_or_empty_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "extra_spend_tag_headers", ["x-org-id"], raising=False)

    assert StandardLoggingPayloadSetup._get_extra_header_tags(proxy_server_request={"headers": {}}) is None
    assert (
        StandardLoggingPayloadSetup._get_extra_header_tags(proxy_server_request={"headers": {"x-org-id": ""}}) is None
    )


def test_get_extra_header_tags_preserves_configured_header_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "extra_spend_tag_headers", ["x-second", "x-first"], raising=False)

    assert StandardLoggingPayloadSetup._get_extra_header_tags(
        proxy_server_request={"headers": {"x-first": "1", "x-second": "2"}}
    ) == ["x-second: 2", "x-first: 1"]


def test_get_request_tags_includes_extra_header_tag_with_user_agent_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "extra_spend_tag_headers", ["X-Org-Id"], raising=False)

    assert StandardLoggingPayloadSetup.get_request_tags(
        litellm_params={},
        proxy_server_request={
            "headers": {
                "user-agent": "litellm/1.0",
                "x-org-id": "org_1",
            }
        },
    ) == ["User-Agent: litellm", "User-Agent: litellm/1.0", "X-Org-Id: org_1"]


def test_response_cost_calculator_with_response_cost_in_hidden_params(logging_obj):
    from litellm import Router

    router = Router(
        model_list=[
            {
                "model_name": "DeepSeek-R1",
                "litellm_params": {
                    "model": "together_ai/deepseek-ai/DeepSeek-R1",
                },
                "model_info": {
                    "access_groups": ["agent-models"],
                    "supports_tool_choice": True,
                    "supports_function_calling": True,
                    "input_cost_per_token": 100,
                    "output_cost_per_token": 100,
                },
            }
        ]
    )

    mock_response = router.completion(
        model="DeepSeek-R1",
        messages=[{"role": "user", "content": "Hey"}],
        mock_response="Hello, world!",
    )

    response_cost = logging_obj.response_cost_calculator(
        result=mock_response,
    )

    assert response_cost is not None
    assert response_cost > 100


def test_response_cost_calculator_native_generate_content_body_uses_usage_metadata():
    """
    Regression for LIT-4076: a native Google :generateContent body reports tokens
    under ``usageMetadata`` rather than ``usage``, so the cost calculator read 0
    tokens and returned 0.0 synchronously. The calculator now transforms the native
    body (as the async logging path does) so the cost is the real non-zero amount.
    """
    from litellm.types.llms.vertex_ai import GenerateContentResponseBody
    from litellm.types.utils import ModelResponse, Usage

    logging_obj = LitellmLogging(
        model="gemini-2.5-flash",
        messages=[{"role": "user", "content": "Hey"}],
        stream=False,
        call_type="agenerate_content",
        start_time=time.time(),
        litellm_call_id="lit4076",
        function_id="lit4076",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "gemini"
    logging_obj.optional_params = {}

    native_body = GenerateContentResponseBody(
        candidates=[{"content": {"parts": [{"text": "hi"}], "role": "model"}, "finishReason": "STOP"}],
        usageMetadata={
            "promptTokenCount": 1000,
            "candidatesTokenCount": 500,
            "totalTokenCount": 1500,
        },
    )

    expected_cost = litellm.completion_cost(
        completion_response=ModelResponse(
            model="gemini-2.5-flash",
            usage=Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        ),
        model="gemini-2.5-flash",
        custom_llm_provider="gemini",
    )
    assert expected_cost > 0

    cost = logging_obj.response_cost_calculator(result=native_body)
    assert cost == pytest.approx(expected_cost)


def _gemini_tts_wav_base64() -> str:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(bytes(range(256)) * 8)
    return base64.b64encode(buffer.getvalue()).decode()


def _gemini_tts_reply(wav_base64: str) -> dict[str, object]:
    return {
        "candidates": [
            {
                "content": {"parts": [{"inlineData": {"mimeType": "audio/wav", "data": wav_base64}}], "role": "model"},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 40, "totalTokenCount": 47},
        "modelVersion": "gemini-3.8-flash-tts",
    }


def test_native_generate_content_logs_the_tts_audio_the_caller_received():
    wav_base64: Final = _gemini_tts_wav_base64()
    reply: Final = _gemini_tts_reply(wav_base64)
    logging_obj: Final = LitellmLogging(
        model="gemini-3.8-flash-tts",
        messages=[{"role": "user", "content": "Say hello"}],
        stream=False,
        call_type="agenerate_content",
        start_time=time.time(),
        litellm_call_id="tts-wav",
        function_id="tts-wav",
    )
    logging_obj.update_environment_variables(litellm_params={}, optional_params={}, model="gemini-3.8-flash-tts")
    logging_obj.model_call_details["httpx_response"] = httpx.Response(200, json=reply)

    logged: Final = logging_obj.normalize_endpoint_logging_result(reply)

    assert isinstance(logged, litellm.ModelResponse)
    assert logged.choices[0].message.audio.data == wav_base64


def test_response_cost_calculator_does_not_transform_non_generate_content_dict():
    """The native-body transform must only run for generate_content call types, so a
    plain dict on a chat completion call is left untouched (no spurious Gemini cost)."""
    logging_obj = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hey"}],
        stream=False,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="lit4076-2",
        function_id="lit4076-2",
    )
    logging_obj.optional_params = {}

    cost = logging_obj.response_cost_calculator(
        result={"usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 500}}
    )
    assert not cost


def _file_content_logging_obj(call_type: str) -> LitellmLogging:
    logging_obj = LitellmLogging(
        model="gemini-3-flash-preview",
        messages="default-message-value",
        stream=False,
        call_type=call_type,
        start_time=time.time(),
        litellm_call_id=f"file-content-{call_type}",
        function_id=f"file-content-{call_type}",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "vertex_ai"
    logging_obj.model_call_details["input"] = "default-message-value"
    logging_obj.optional_params = {}
    return logging_obj


@pytest.mark.parametrize("call_type", ["afile_content", "file_content"])
def test_file_content_call_is_not_billed(call_type):
    """
    Regression for #35130: file content retrieval has no token usage, but ``function_setup``
    stores the ``"default-message-value"`` placeholder as the logged input, which the cost
    calculator then token-priced, billing every call at exactly 3 * input_cost_per_token.
    """
    result = HttpxBinaryResponseContent(httpx.Response(status_code=200, content=b"file contents"))

    cost = _file_content_logging_obj(call_type).response_cost_calculator(result=result)

    assert cost == 0.0


@pytest.mark.parametrize("call_type", ["aspeech", "speech"])
def test_speech_call_is_still_priced_from_input_characters(call_type):
    """tts bills per input character, so speech call types must keep passing the input along."""
    logging_obj = LitellmLogging(
        model="tts-1",
        messages="the quick brown fox jumped over the lazy dogs",
        stream=False,
        call_type=call_type,
        start_time=time.time(),
        litellm_call_id=f"speech-{call_type}",
        function_id=f"speech-{call_type}",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    logging_obj.model_call_details["input"] = "the quick brown fox jumped over the lazy dogs"
    logging_obj.optional_params = {}

    result = HttpxBinaryResponseContent(httpx.Response(status_code=200, content=b"audio bytes"))

    cost = logging_obj.response_cost_calculator(result=result)

    assert cost is not None
    assert cost > 0


def test_sentry_event_scrubber_initialization(monkeypatch):
    import sentry_sdk

    mock_init = MagicMock()
    monkeypatch.setattr(sentry_sdk, "init", mock_init)
    monkeypatch.setenv("SENTRY_DSN", "https://key@sentry.example/1")
    monkeypatch.delenv("SENTRY_SEND_DEFAULT_PII", raising=False)
    _reset_sentry_globals(monkeypatch)

    set_callbacks(["sentry"])

    mock_init.assert_called_once()
    call_args = mock_init.call_args[1]
    assert call_args["send_default_pii"] is False
    assert call_args["event_scrubber"].recursive is True
    assert {name.lower() for name in SENTRY_PII_DENYLIST} <= {
        name.lower() for name in call_args["event_scrubber"].denylist
    }
    assert call_args["before_send"] is call_args["before_send_transaction"]


def test_sentry_send_default_pii_opt_in(monkeypatch):
    import sentry_sdk

    mock_init = MagicMock()
    monkeypatch.setattr(sentry_sdk, "init", mock_init)
    monkeypatch.setenv("SENTRY_DSN", "https://key@sentry.example/1")
    monkeypatch.setenv("SENTRY_SEND_DEFAULT_PII", "true")
    _reset_sentry_globals(monkeypatch)

    set_callbacks(["sentry"])

    call_args = mock_init.call_args[1]
    assert call_args["send_default_pii"] is True
    assert not {name.lower() for name in SENTRY_PII_DENYLIST} & {
        name.lower() for name in call_args["event_scrubber"].denylist
    }


def test_get_masked_values():
    from litellm.litellm_core_utils.litellm_logging import get_masked_values

    sensitive_object = {
        "mode": "pre_call",
        "api_key": "sensitive_api_key",
        "payload": True,
        "api_base": "sensitive_api_base",
        "dev_info": True,
        "metadata": None,
        "breakdown": True,
        "guardrail": "azure/text_moderations",
        "default_on": False,
        "guard_name": None,
        "project_id": None,
        "aws_role_name": None,
        "lasso_user_id": None,
        "aws_region_name": None,
        "aws_profile_name": None,
        "aws_session_name": None,
        "aws_sts_endpoint": None,
        "guardrailVersion": None,
        "output_parse_pii": None,
        "aws_access_key_id": None,
        "aws_session_token": None,
        "presidio_language": "en",
        "mock_redacted_text": None,
        "severity_threshold": "5",
        "category_thresholds": None,
        "guardrailIdentifier": None,
        "pangea_input_recipe": None,
        "pii_entities_config": {},
        "mask_request_content": None,
        "pangea_output_recipe": None,
        "aws_secret_access_key": None,
        "detect_secrets_config": None,
        "lasso_conversation_id": None,
        "mask_response_content": None,
        "aws_web_identity_token": None,
        "presidio_analyzer_api_base": None,
        "presidio_ad_hoc_recognizers": None,
        "aws_bedrock_runtime_endpoint": None,
        "presidio_anonymizer_api_base": None,
        "vertex_credentials": "{sensitive_api_key}",
    }
    masked_values = get_masked_values(sensitive_object, unmasked_length=4, number_of_asterisks=4)
    assert masked_values["presidio_anonymizer_api_base"] is None
    assert masked_values["vertex_credentials"] == "{s****y}"


def test_get_masked_values_keeps_original_non_string_key_behavior():
    from typing import cast

    from litellm.litellm_core_utils.litellm_logging import get_masked_values

    with pytest.raises(AttributeError):
        get_masked_values({"api_key": cast(object, {1: "value"})})


@pytest.mark.asyncio
async def test_e2e_generate_cold_storage_object_key_successful():
    """
    Test end-to-end generation of cold storage object key when cold storage is properly configured.
    """
    from datetime import datetime, timezone
    from unittest.mock import patch

    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Create test data
    start_time = datetime(2025, 1, 15, 10, 30, 45, 123456, timezone.utc)
    response_id = "chatcmpl-test-12345"
    team_alias = "test-team"

    with (
        patch("litellm.cold_storage_custom_logger", return_value="s3"),
        patch("litellm.integrations.s3.get_s3_object_key") as mock_get_s3_key,
    ):
        # Mock the S3 object key generation to return a predictable result
        mock_get_s3_key.return_value = "2025-01-15/time-10-30-45-123456_chatcmpl-test-12345.json"

        # Call the function
        result = StandardLoggingPayloadSetup._generate_cold_storage_object_key(
            start_time=start_time, response_id=response_id, team_alias=team_alias
        )

        # Verify the S3 function was called with correct parameters
        mock_get_s3_key.assert_called_once_with(
            s3_path="",  # Empty path as default
            prefix="",  # No prefix for cold storage
            start_time=start_time,
            s3_file_name="time-10-30-45-123456_chatcmpl-test-12345",
            partition_granularity="day",
        )

        # Verify the result
        assert result == "2025-01-15/time-10-30-45-123456_chatcmpl-test-12345.json"
        assert result is not None
        assert isinstance(result, str)


@pytest.mark.asyncio
async def test_e2e_generate_cold_storage_object_key_with_custom_logger_s3_path():
    """
    Test that _generate_cold_storage_object_key uses s3_path from custom logger instance.
    """
    from datetime import datetime, timezone
    from unittest.mock import MagicMock, patch

    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Create test data
    start_time = datetime(2025, 1, 15, 10, 30, 45, 123456, timezone.utc)
    response_id = "chatcmpl-test-12345"

    # Create mock custom logger with s3_path
    mock_custom_logger = MagicMock()
    mock_custom_logger.s3_path = "storage"

    with (
        patch("litellm.cold_storage_custom_logger", "s3_v2"),
        patch("litellm.logging_callback_manager.get_active_custom_logger_for_callback_name") as mock_get_logger,
        patch("litellm.integrations.s3.get_s3_object_key") as mock_get_s3_key,
    ):
        # Setup mocks
        mock_get_logger.return_value = mock_custom_logger
        mock_get_s3_key.return_value = "storage/2025-01-15/time-10-30-45-123456_chatcmpl-test-12345.json"

        # Call the function
        result = StandardLoggingPayloadSetup._generate_cold_storage_object_key(
            start_time=start_time, response_id=response_id
        )

        # Verify logger was queried correctly
        mock_get_logger.assert_called_once_with("s3_v2")

        # Verify the S3 function was called with the custom logger's s3_path
        mock_get_s3_key.assert_called_once_with(
            s3_path="storage",  # Should use custom logger's s3_path
            prefix="",
            start_time=start_time,
            s3_file_name="time-10-30-45-123456_chatcmpl-test-12345",
            partition_granularity="day",
        )

        # Verify the result
        assert result == "storage/2025-01-15/time-10-30-45-123456_chatcmpl-test-12345.json"


@pytest.mark.asyncio
async def test_e2e_generate_cold_storage_object_key_with_logger_no_s3_path():
    """
    Test that _generate_cold_storage_object_key falls back to empty s3_path when logger has no s3_path.
    """
    from datetime import datetime, timezone
    from unittest.mock import MagicMock, patch

    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Create test data
    start_time = datetime(2025, 1, 15, 10, 30, 45, 123456, timezone.utc)
    response_id = "chatcmpl-test-12345"

    # Create mock custom logger without s3_path
    mock_custom_logger = MagicMock()
    mock_custom_logger.s3_path = None  # or could be missing attribute

    with (
        patch("litellm.cold_storage_custom_logger", "s3_v2"),
        patch("litellm.logging_callback_manager.get_active_custom_logger_for_callback_name") as mock_get_logger,
        patch("litellm.integrations.s3.get_s3_object_key") as mock_get_s3_key,
    ):
        # Setup mocks
        mock_get_logger.return_value = mock_custom_logger
        mock_get_s3_key.return_value = "2025-01-15/time-10-30-45-123456_chatcmpl-test-12345.json"

        # Call the function
        result = StandardLoggingPayloadSetup._generate_cold_storage_object_key(
            start_time=start_time, response_id=response_id
        )

        # Verify the S3 function was called with empty s3_path (fallback)
        mock_get_s3_key.assert_called_once_with(
            s3_path="",  # Should fall back to empty string
            prefix="",
            start_time=start_time,
            s3_file_name="time-10-30-45-123456_chatcmpl-test-12345",
            partition_granularity="day",
        )

        # Verify the result
        assert result == "2025-01-15/time-10-30-45-123456_chatcmpl-test-12345.json"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "folders"),
    [
        pytest.param(
            {"AZURE_STORAGE_USE_TEAM_PREFIX": "true", "AZURE_STORAGE_USE_KEY_PREFIX": "true"},
            "analytics/svc_prod/",
            id="team-and-key",
        ),
        pytest.param({"AZURE_STORAGE_USE_KEY_PREFIX": "true"}, "svc_prod/", id="key-only"),
        pytest.param({}, "", id="neither"),
    ],
)
async def test_cold_storage_key_names_the_team_and_key_folders_the_azure_data_lake_logger_writes_to(
    monkeypatch, settings, folders
):
    """The spend log row's key is the file the Azure Data Lake logger writes, so the Logs page reads the log back
    from inside the folders that logger's settings turn on"""
    from litellm.integrations.azure_storage.azure_storage import AzureBlobStorageLogger
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME", "test-account")
    monkeypatch.setenv("AZURE_STORAGE_FILE_SYSTEM", "test-container")
    monkeypatch.delenv("AZURE_STORAGE_USE_TEAM_PREFIX", raising=False)
    monkeypatch.delenv("AZURE_STORAGE_USE_KEY_PREFIX", raising=False)
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    logger: Final = AzureBlobStorageLogger()
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "azure_storage")
    monkeypatch.setattr(litellm, "callbacks", [logger])
    for registered in ("success_callback", "failure_callback", "_async_success_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, registered, [])

    metadata: Final = StandardLoggingPayloadSetup.get_standard_logging_metadata(
        metadata={"user_api_key_team_alias": "analytics", "user_api_key_alias": "svc/prod"},
        start_time=dt_object(2025, 1, 15, 10, 30, 45, 123456, datetime.timezone.utc),
        response_id="chatcmpl-test-12345",
    )

    assert metadata["cold_storage_object_key"] == f"{folders}2025-01-15/time-10-30-45-123456_chatcmpl-test-12345.json"


@pytest.mark.asyncio
async def test_e2e_generate_cold_storage_object_key_not_configured():
    """
    Test end-to-end generation of cold storage object key when cold storage is not configured.
    """
    from datetime import datetime, timezone
    from unittest.mock import patch

    import litellm
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Create test data
    start_time = datetime(2025, 1, 15, 10, 30, 45, 123456, timezone.utc)
    response_id = "chatcmpl-test-67890"
    team_alias = "another-team"

    # Use patch to ensure test isolation
    with patch.object(litellm, "cold_storage_custom_logger", None):
        # Call the function
        result = StandardLoggingPayloadSetup._generate_cold_storage_object_key(
            start_time=start_time, response_id=response_id, team_alias=team_alias
        )

    # Verify the result is None when cold storage is not configured
    assert result is None


def test_get_final_response_obj_with_empty_response_obj_and_list_init():
    """
    Test get_final_response_obj when response_obj is empty dict and init_response_obj is a list.

    When response_obj is empty (falsy), the method should return init_response_obj if it's a list.
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Create test objects
    class TestObject1:
        def __init__(self):
            self.name = "Object1"

    class TestObject2:
        def __init__(self):
            self.name = "Object2"

    obj1 = TestObject1()
    obj2 = TestObject2()

    # Test case: empty response_obj, list init_response_obj
    response_obj = {}
    init_response_obj = [obj1, obj2]
    kwargs = {}

    # Call the method
    result = StandardLoggingPayloadSetup.get_final_response_obj(
        response_obj=response_obj, init_response_obj=init_response_obj, kwargs=kwargs
    )

    # Verify the result
    assert result == [obj1, obj2]
    assert result is init_response_obj  # Should be the exact same list object
    assert len(result) == 2
    assert result[0].name == "Object1"
    assert result[1].name == "Object2"


def test_get_final_response_obj_stores_the_text_a_post_call_guardrail_served():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
    from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY, ServedChoiceText

    raw = {
        "id": "x",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Card: 4111 1111 1111 1111"},
            }
        ],
    }

    logged = StandardLoggingPayloadSetup.get_final_response_obj(
        response_obj=raw,
        init_response_obj=raw,
        kwargs={SERVED_OUTPUT_TEXTS_KEY: (ServedChoiceText("Card: <CREDIT_CARD>"),)},
    )
    untouched = StandardLoggingPayloadSetup.get_final_response_obj(response_obj=raw, init_response_obj=raw, kwargs={})

    assert isinstance(logged, dict)
    assert logged["choices"][0]["message"]["content"] == "Card: <CREDIT_CARD>"
    assert logged["choices"][0]["finish_reason"] == "stop"
    assert untouched == raw


def test_get_final_response_obj_redacts_the_served_text_when_message_logging_is_off(monkeypatch: pytest.MonkeyPatch):
    import litellm
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
    from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY, ServedChoiceText

    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    raw = {
        "id": "x",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Card: 4111", "refusal": "Not 4111"},
            }
        ],
    }

    logged = StandardLoggingPayloadSetup.get_final_response_obj(
        response_obj=raw,
        init_response_obj=raw,
        kwargs={
            SERVED_OUTPUT_TEXTS_KEY: (ServedChoiceText("Card: <CREDIT_CARD>", "Not <CREDIT_CARD>"),),
            "litellm_params": {},
        },
    )

    assert isinstance(logged, dict)
    assert "<CREDIT_CARD>" not in json.dumps(logged), logged
    assert "4111" not in json.dumps(logged), logged


def test_get_usage_as_dict():
    """
    Test get_usage_as_dict returns usage as plain dict from response_obj or combined_usage_object.
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
    from litellm.types.utils import Usage

    # Test case 1: None response_obj returns empty usage dict
    result = StandardLoggingPayloadSetup.get_usage_as_dict(response_obj=None)
    assert result == {}

    # Test case 2: Empty response_obj returns empty usage dict
    result = StandardLoggingPayloadSetup.get_usage_as_dict(response_obj={})
    assert result == {}

    # Test case 3: combined_usage_object takes priority
    combined = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    result = StandardLoggingPayloadSetup.get_usage_as_dict(
        response_obj={"usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        combined_usage_object=combined,
    )
    assert result["prompt_tokens"] == 10
    assert result["completion_tokens"] == 5
    assert result["total_tokens"] == 15

    # Test case 4: response_obj with usage dict
    result = StandardLoggingPayloadSetup.get_usage_as_dict(
        response_obj={"usage": {"prompt_tokens": 20, "completion_tokens": 30}}
    )
    assert result == {"prompt_tokens": 20, "completion_tokens": 30}

    # Test case 5: response_obj with no usage key returns empty
    result = StandardLoggingPayloadSetup.get_usage_as_dict(response_obj={"id": "resp-1", "choices": []})
    assert result == {}


@pytest.mark.parametrize(
    "usage, include_usage",
    [(None, False), (None, True), ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, True)],
)
def test_logging_preserves_missing_usage_without_accepting_request_metadata(
    logging_obj: Logging, usage: dict[str, int] | None, include_usage: bool
) -> None:
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import convert_to_model_response_object

    now: Final = datetime_unit_test(2026, 1, 1, 12, 0, 0)
    response: Final[ModelResponse] = convert_to_model_response_object(
        response_object={"id": "usage-coverage", "choices": [], **({"usage": usage} if include_usage else {})},
        model_response_object=ModelResponse(),
    )
    payload: Final = get_standard_logging_object_payload(
        kwargs={"litellm_params": {"metadata": {"usage_object": {"prompt_tokens": 99, "completion_tokens": 99}}}},
        init_response_obj=response,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )
    assert payload is not None
    assert payload["metadata"]["usage_object"] == (response.usage.model_dump() if usage is not None else {})
    assert (payload["prompt_tokens"], payload["completion_tokens"], payload["total_tokens"]) == (0, 0, 0)


@pytest.mark.parametrize("status", ["success", "failure"])
@pytest.mark.parametrize("strip", [True, False])
def test_standard_logging_payload_drops_file_parts_only_under_strip_base64_files_from_logs(
    logging_obj: Logging, monkeypatch: pytest.MonkeyPatch, strip: bool, status: Literal["success", "failure"]
) -> None:
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    now: Final = datetime_unit_test(2026, 1, 1, 12, 0, 0)
    text: Final = {"type": "text", "text": "What is in this scan"}
    image: Final = {"type": "image_url", "image_url": {"url": "https://example.com/scan.png"}}
    document: Final = {"type": "file", "file": {"file_id": "file-123"}}
    request_messages: Final = [{"role": "user", "content": [image, text, document]}]

    payload: Final = get_standard_logging_object_payload(
        kwargs={"messages": request_messages, "system": "Be brief"},
        init_response_obj=ModelResponse() if status == "success" else None,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status=status,
    )

    assert payload is not None
    assert payload["messages"] == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": [text] if strip else [image, text, document]},
    ]
    assert request_messages == [{"role": "user", "content": [image, text, document]}]


_FIXED_LOG_TIME: Final = datetime.datetime(2026, 1, 1)


@pytest.mark.parametrize("strip", [True, False])
@pytest.mark.parametrize("moment", ["_log_provider_request_sent", "_log_provider_response_received"])
def test_sentry_breadcrumb_drops_attachments_only_under_strip_base64_files_from_logs(
    logging_obj: Logging, monkeypatch: pytest.MonkeyPatch, strip: bool, moment: str
) -> None:
    breadcrumb: Final = MagicMock()
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    monkeypatch.setattr(litellm_logging, "add_breadcrumb", breadcrumb)
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this scan"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
            ],
        }
    ]
    logging_obj.model_call_details = {
        "messages": messages,
        "input": [{"role": "user", "content": json.dumps({"messages": messages})}],
        "additional_args": {"complete_input_dict": {"model": "gpt-4o", "messages": messages}},
        "litellm_params": {
            "proxy_server_request": {
                "url": "/v1/chat/completions",
                "body": {"messages": messages},
                "originating_request_masked": {"messages": messages},
            }
        },
        "retried_request_body": {"model": "gpt-4o", "messages": messages},
    }

    getattr(logging_obj, moment)("sentry", None)

    logged: Final = breadcrumb.call_args.kwargs["message"]
    assert (logged.count("What is in this scan"), logged.count("QUJD")) == ((4, 0) if strip else (6, 6))
    assert logging_obj.model_call_details["messages"][0]["content"][1]["type"] == "image_url"


@pytest.mark.parametrize("strip", [True, False])
@pytest.mark.parametrize(
    ("callback", "logger_global", "recorded_key", "succeeds"),
    [("helicone", "heliconeLogger", "messages", True), ("lunary", "lunaryLogger", "input", False)],
)
def test_string_callback_gets_the_stripped_messages_when_the_call_input_is_the_provider_body_as_text(
    monkeypatch: pytest.MonkeyPatch, strip: bool, callback: str, logger_global: str, recorded_key: str, succeeds: bool
) -> None:
    logger: Final = MagicMock()
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    monkeypatch.setattr(litellm_logging, logger_global, logger, raising=False)
    question: Final = {"type": "text", "text": "What is in this scan"}
    image: Final = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}
    messages: Final = [{"role": "user", "content": [question, image]}]
    provider_input: Final = [{"role": "user", "content": json.dumps({"messages": messages})}]
    logging_obj: Final = LitellmLogging(
        model="claude-sonnet-4-5",
        messages=messages,
        stream=False,
        call_type="completion",
        start_time=_FIXED_LOG_TIME,
        litellm_call_id="provider-body-input",
        function_id="provider-body-input",
        dynamic_success_callbacks=[callback] if succeeds else None,
        dynamic_failure_callbacks=None if succeeds else [callback],
    )
    logging_obj.update_environment_variables(litellm_params={"metadata": {}}, optional_params={})
    logging_obj.model_call_details["input"] = provider_input

    if succeeds:
        logging_obj.success_handler(ModelResponse(), _FIXED_LOG_TIME, _FIXED_LOG_TIME)
    else:
        logging_obj.failure_handler(ValueError("refused"), "traceback", _FIXED_LOG_TIME, _FIXED_LOG_TIME)

    (call,) = logger.log_success.call_args_list if succeeds else logger.log_event.call_args_list
    assert call.kwargs[recorded_key] == ([{"role": "user", "content": [question]}] if strip else provider_input)


class _PayloadMessagesRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final[list[object]] = []  # mutable-ok: records each logged payload

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.logged.append((kwargs.get("standard_logging_object") or {}).get("messages"))


@pytest.mark.asyncio
@pytest.mark.parametrize("strip", [True, False])
async def test_async_success_payload_drops_file_parts_only_under_strip_base64_files_from_logs(
    monkeypatch: pytest.MonkeyPatch, strip: bool
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    text: Final = {"type": "text", "text": "What is in this scan"}
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "QUJD" * 100}}
    request_messages: Final = [{"role": "user", "content": [text, image]}]
    recorder: Final = _PayloadMessagesRecorder()
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=request_messages,
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime.now(),
        litellm_call_id="strip-async",
        function_id="strip-async",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True, "metadata": {}}, optional_params={})
    now: Final = datetime.datetime(2026, 1, 1)

    await logging_obj.async_success_handler(ModelResponse(id="chatcmpl-strip-async"), now, now)

    logged_types: Final = [[part["type"] for part in message["content"]] for message in recorder.logged[0]]
    assert len(recorder.logged) == 1
    assert logged_types == ([["text"]] if strip else [["text", "image_url"]])
    assert request_messages == [{"role": "user", "content": [text, image]}]


@pytest.mark.parametrize("turn_off_message_logging", [True, False])
def test_standard_logging_payload_redacts_recovered_provider_errors_when_message_logging_is_off(
    logging_obj: Logging, monkeypatch: pytest.MonkeyPatch, turn_off_message_logging: bool
) -> None:
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    monkeypatch.setattr(litellm, "turn_off_message_logging", turn_off_message_logging)
    echoed: Final = "-".join(("echoed", "prompt", str(uuid.uuid4())))
    logging_obj.record_recovered_provider_errors(
        [
            {
                "attempt": 1,
                "status_code": 400,
                "trigger": "thinking_strip",
                "error_type": "invalid_request_error",
                "error_message": f"messages.0.content: {echoed}",
            }
        ]
    )
    now: Final = datetime_unit_test(2026, 1, 1, 12, 0, 0)

    payload: Final = get_standard_logging_object_payload(
        kwargs=logging_obj.model_call_details,
        init_response_obj={"id": "msg_1", "type": "message", "content": []},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    expected_message: Final = REDACTED_BY_LITELLM if turn_off_message_logging else f"messages.0.content: {echoed}"
    assert payload["recovered_provider_errors"] == [
        {
            "attempt": 1,
            "status_code": 400,
            "trigger": "thinking_strip",
            "error_type": "invalid_request_error",
            "error_message": expected_message,
        }
    ], payload["recovered_provider_errors"]


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ({"tokens": {"input_tokens": 7, "output_tokens": 3}}, (7, 3, 10)),
        ({"tokens": {}, "billed_units": {"total_tokens": 42}}, (42, 0, 42)),
        ({"tokens": {"output_tokens": 3}, "billed_units": {"total_tokens": 12}}, (9, 3, 12)),
        ({"tokens": {"input_tokens": 7, "output_tokens": 3}, "billed_units": {"total_tokens": 0}}, (7, 3, 0)),
        ({"billed_units": {"input_tokens": 7, "output_tokens": 3}}, (7, 3, 10)),
        (
            {
                "tokens": {"input_tokens": 7, "output_tokens": 3},
                "billed_units": {"input_tokens": 90, "output_tokens": 10, "total_tokens": 12},
            },
            (7, 3, 12),
        ),
        (
            {
                "tokens": {"input_tokens": 0, "output_tokens": 0},
                "billed_units": {"input_tokens": 90, "output_tokens": 10, "total_tokens": 12},
            },
            (0, 0, 12),
        ),
        (
            {
                "tokens": {"input_tokens": None, "output_tokens": None},
                "billed_units": {"input_tokens": 7, "output_tokens": 3, "total_tokens": None},
            },
            (7, 3, 10),
        ),
        ({"tokens": {"input_tokens": 0}}, (0, 0, 0)),
        (None, None),
        ({}, None),
        ({"tokens": None, "billed_units": None}, None),
        ({"billed_units": {"search_units": 3}}, None),
    ],
)
def test_rerank_metadata_reaches_standard_and_spend_logs(
    logging_obj: Logging, meta: dict[str, object] | None, expected: tuple[int, int, int] | None
) -> None:
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    now: Final = datetime_unit_test(2026, 1, 1, 12, 0, 0)
    native: Final = {"id": "rerank-usage", "results": [{"index": 0, "relevance_score": 0.9}], "meta": meta}
    response: Final = RerankResponse.model_validate(native)
    counts: Final = expected if expected is not None else (0, 0, 0)
    expected_usage: Final = dict(zip(("prompt_tokens", "completion_tokens", "total_tokens"), counts))
    assert response.model_dump() == native
    usage: Final = StandardLoggingPayloadSetup.get_usage_from_response_obj(response.model_dump())
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == counts
    assert StandardLoggingPayloadSetup.get_usage_as_dict(response.model_dump()) == (
        expected_usage if expected is not None else {}
    )
    kwargs: Final = {"model": "rerank-model", "call_type": "arerank", "litellm_params": {"metadata": {}}}
    standard: Final = get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj=response,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )
    assert standard is not None
    assert (standard["prompt_tokens"], standard["completion_tokens"], standard["total_tokens"]) == counts
    assert standard["metadata"]["usage_object"] == (expected_usage if expected is not None else {})
    spend: Final = get_logging_payload(
        kwargs={**kwargs, "standard_logging_object": standard}, response_obj=response, start_time=now, end_time=now
    )
    assert (spend["prompt_tokens"], spend["completion_tokens"], spend["total_tokens"]) == counts


@pytest.mark.parametrize("combined", [None, Usage(prompt_tokens=11, completion_tokens=2, total_tokens=13)])
@pytest.mark.parametrize("explicit_usage", [{}, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}])
def test_rerank_metadata_does_not_override_explicit_or_combined_usage(
    combined: Usage | None, explicit_usage: dict[str, int]
) -> None:
    response: Final = {"results": [], "meta": {"tokens": {"input_tokens": 42}}, "usage": explicit_usage}
    expected: Final = combined.model_dump() if combined is not None else explicit_usage
    assert StandardLoggingPayloadSetup.get_usage_as_dict(response, combined) == expected
    usage: Final = StandardLoggingPayloadSetup.get_usage_from_response_obj(response, combined)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        expected.get("prompt_tokens", 0),
        expected.get("completion_tokens", 0),
        expected.get("total_tokens", 0),
    )


@pytest.mark.parametrize(
    "response",
    [
        {"meta": {"tokens": {"input_tokens": 42}}},
        {"results": [], "meta": {"tokens": {"input_tokens": "invalid"}}},
    ],
)
def test_rerank_metadata_ignores_unrelated_and_invalid_responses(response: dict[str, object]) -> None:
    assert StandardLoggingPayloadSetup.get_usage_as_dict(response) == {}
    usage: Final = StandardLoggingPayloadSetup.get_usage_from_response_obj(response)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (0, 0, 0)


@pytest.mark.parametrize(
    ("meta", "provider_usage"),
    [
        ({"billed_units": {"total_tokens": 99}, "tokens": {}}, {"total_tokens": 99}),
        ({"billed_units": {"search_units": 1}, "tokens": {}}, {"search_units": 1, "cost": 0.002}),
        ({"tokens": {"input_tokens": 7, "output_tokens": 3}}, {"prompt_tokens": 500, "total_tokens": 500}),
        (None, {"search_units": 1, "cost": 0.002}),
    ],
)
def test_rerank_provider_usage_does_not_change_logged_tokens(
    logging_obj: Logging, meta: dict[str, object] | None, provider_usage: dict[str, object]
) -> None:
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    now: Final = datetime_unit_test(2026, 1, 1, 12, 0, 0)
    kwargs: Final = {"model": "rerank-model", "call_type": "arerank", "litellm_params": {"metadata": {}}}

    def logged(response: RerankResponse) -> tuple[object, ...]:
        standard: Final = get_standard_logging_object_payload(
            kwargs=kwargs,
            init_response_obj=response,
            start_time=now,
            end_time=now,
            logging_obj=logging_obj,
            status="success",
        )
        assert standard is not None
        spend: Final = get_logging_payload(
            kwargs={**kwargs, "standard_logging_object": standard}, response_obj=response, start_time=now, end_time=now
        )
        return (
            StandardLoggingPayloadSetup.get_usage_as_dict(response.model_dump()),
            standard["metadata"]["usage_object"],
            (standard["prompt_tokens"], standard["completion_tokens"], standard["total_tokens"]),
            (spend["prompt_tokens"], spend["completion_tokens"], spend["total_tokens"]),
        )

    results: Final = [{"index": 0, "relevance_score": 0.9}]
    with_provider_usage: Final = RerankResponse(id="rerank", results=results, meta=meta, usage=provider_usage)
    without_provider_usage: Final = RerankResponse(id="rerank", results=results, meta=meta)

    assert with_provider_usage.model_dump(by_alias=True)["usage"] == provider_usage
    assert logged(with_provider_usage) == logged(without_provider_usage)


def test_append_system_prompt_messages():
    """
    Test append_system_prompt_messages prepends system message from kwargs to messages list.
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Test case 1: system in kwargs with existing messages
    kwargs = {"system": "You are a helpful assistant"}
    messages = [{"role": "user", "content": "Hello"}]
    result = StandardLoggingPayloadSetup.append_system_prompt_messages(kwargs=kwargs, messages=messages)
    assert len(result) == 2
    assert result[0] == {"role": "system", "content": "You are a helpful assistant"}
    assert result[1] == {"role": "user", "content": "Hello"}

    # Test case 2: system in kwargs with None messages
    kwargs = {"system": "You are a helpful assistant"}
    result = StandardLoggingPayloadSetup.append_system_prompt_messages(kwargs=kwargs, messages=None)
    assert len(result) == 1
    assert result[0] == {"role": "system", "content": "You are a helpful assistant"}

    # Test case 3: system in kwargs with empty messages list
    kwargs = {"system": "You are a helpful assistant"}
    result = StandardLoggingPayloadSetup.append_system_prompt_messages(kwargs=kwargs, messages=[])
    assert len(result) == 1
    assert result[0] == {"role": "system", "content": "You are a helpful assistant"}

    # Test case 4: duplicate system message should not be added
    kwargs = {"system": "You are a helpful assistant"}
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "Hello"},
    ]
    result = StandardLoggingPayloadSetup.append_system_prompt_messages(kwargs=kwargs, messages=messages)
    assert len(result) == 2
    assert result[0] == {"role": "system", "content": "You are a helpful assistant"}

    # Test case 5: no system in kwargs returns messages unchanged
    kwargs = {}
    messages = [{"role": "user", "content": "Hello"}]
    result = StandardLoggingPayloadSetup.append_system_prompt_messages(kwargs=kwargs, messages=messages)
    assert result == messages

    # Test case 6: None kwargs returns messages unchanged
    result = StandardLoggingPayloadSetup.append_system_prompt_messages(kwargs=None, messages=messages)
    assert result == messages


_SYSTEM_BLOCKS: Final = ({"type": "text", "text": "You are a code reviewer.", "cache_control": {"type": "ephemeral"}},)
_USER_TURN: Final = MappingProxyType({"role": "user", "content": "Say hi"})


@pytest.mark.parametrize(
    "system, messages",
    [
        ([], [dict(_USER_TURN)]),
        (list(_SYSTEM_BLOCKS), [{"role": "system", "content": list(_SYSTEM_BLOCKS)}, dict(_USER_TURN)]),
    ],
    ids=["empty_block_list", "blocks_already_first"],
)
def test_logged_messages_gain_no_extra_system_entry(
    system: list[dict[str, object]], messages: list[dict[str, object]]
) -> None:
    result: Final = StandardLoggingPayloadSetup.append_system_prompt_messages(
        kwargs={"system": system}, messages=messages
    )
    assert result == messages


def test_claude_subscription_pricing_clears_on_api_key_retry() -> None:
    logger: Final = Logging(
        model="claude-sonnet-4-5",
        messages=[],
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="subscription",
        function_id="fn",
    )
    response: Final = litellm.ModelResponse(
        model="claude-sonnet-4-5", usage=litellm.Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110)
    )
    logger.update_from_kwargs(kwargs={"anthropic_auth_type": "claude_subscription"}, custom_llm_provider="anthropic")
    assert logger.response_cost_calculator(response) == 0
    logger.update_from_kwargs(kwargs={}, custom_llm_provider="anthropic")
    assert logger.response_cost_calculator(response) > 0


class _SubscriptionUsageRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.payload: StandardLoggingPayload | None = None
        self.logged: asyncio.Event = asyncio.Event()

    async def async_log_success_event(
        self, kwargs: Mapping[str, StandardLoggingPayload], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.payload = kwargs["standard_logging_object"]
        self.logged.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize(
    "signals, covered",
    (
        ({"status": "allowed"}, True),
        ({"status": "allowed", "overage-in-use": "true"}, False),
        ({}, False),
    ),
)
@pytest.mark.parametrize("saved_credential", (False, True))
async def test_native_messages_logs_subscription_cost_from_upstream_headers(
    monkeypatch: pytest.MonkeyPatch, stream: bool, signals: dict[str, str], covered: bool, saved_credential: bool
) -> None:
    from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX
    from litellm.types.utils import CredentialItem

    model: Final = "claude-subscription-native-test"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"input_cost_per_token": 0.01, "output_cost_per_token": 0.02, "litellm_provider": "anthropic", "mode": "chat"},
    )
    recorder: Final = _SubscriptionUsageRecorder()
    token: Final = ANTHROPIC_OAUTH_TOKEN_PREFIX + "subscription-test"
    if saved_credential:
        credential: Final = CredentialItem(
            credential_name="personal",
            credential_values={"anthropic_auth_type": "claude_subscription", "api_key": token},
            credential_info={"custom_llm_provider": "anthropic"},
        )
        monkeypatch.setattr(litellm, "credential_list", [credential])
        # The proxy creates the logger before the Router selects a deployment.
        proxy_logger: Final = Logging(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            stream=stream,
            call_type="anthropic_messages",
            start_time=datetime.datetime(2026, 1, 1),
            litellm_call_id="subscription",
            function_id="fn",
            dynamic_async_success_callbacks=[recorder],
        )
        auth: Mapping[str, object] = {"litellm_credential_name": "personal", "litellm_logging_obj": proxy_logger}
    else:
        auth = {"api_key": token}
    reply: Final = {
        "id": "msg_subscription_native",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }
    events: Final = (
        {
            "type": "message_start",
            "message": {
                **reply,
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 100, "output_tokens": 0},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 10},
        },
        {"type": "message_stop"},
    )
    body: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()
    headers: Final = {f"anthropic-ratelimit-unified-{key}": value for key, value in signals.items()}
    upstream: Final = AsyncHTTPHandler(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/event-stream" if stream else "application/json", **headers},
                request=request,
                content=body if stream else json.dumps(reply).encode(),
            )
        )
    )
    try:
        result: Final = await litellm.anthropic.messages.acreate(
            model=f"anthropic/{model}",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            client=upstream,
            stream=stream,
            metadata=None if saved_credential else {"used_client_oauth_token": True},
            callbacks=[recorder],
            **auth,
        )
        if stream:
            async for _ in result:
                pass
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)
    finally:
        await upstream.close()
    payload: Final = recorder.payload
    assert payload is not None
    subscription_covered: Final = covered or (saved_credential and not signals)
    assert payload["response_cost"] == pytest.approx(0.0 if subscription_covered else 100 * 0.01 + 10 * 0.02)
    assert payload["metadata"].get("claude_subscription_usage") == (
        {
            "is_overage": not subscription_covered,
            "status": signals.get("status"),
            "overage_status": None,
        }
        if signals or saved_credential
        else None
    )


class _LoggedMessagesRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.messages: object = None
        self.logged: asyncio.Event = asyncio.Event()

    async def async_log_success_event(
        self, kwargs: Mapping[str, StandardLoggingPayload], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.messages = kwargs["standard_logging_object"]["messages"]
        self.logged.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "system",
    [
        "You are a code reviewer.",
        [{"type": "text", "text": "You are a code reviewer.", "cache_control": {"type": "ephemeral"}}],
    ],
    ids=["text", "content_blocks"],
)
async def test_anthropic_messages_system_prompt_reaches_logged_messages(system: str | list[dict[str, object]]) -> None:
    recorder: Final = _LoggedMessagesRecorder()
    user_turn: Final = {"role": "user", "content": "Say hi"}
    reply: Final = {
        "id": "msg_system_prompt_logging",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 1},
    }
    upstream: Final = AsyncHTTPHandler(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply, request=request))
    )
    try:
        await litellm.anthropic.messages.acreate(
            model="anthropic/claude-sonnet-5-5",
            max_tokens=16,
            system=system,
            messages=[user_turn],
            api_key="sk-test",
            client=upstream,
            callbacks=[recorder],
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)
    finally:
        await upstream.close()
    assert recorder.messages == [{"role": "system", "content": system}, user_turn]


@pytest.mark.asyncio
async def test_async_success_handler_sets_standard_logging_object_for_pass_through_endpoints():
    """
    Test that async_success_handler sets standard_logging_object for pass-through endpoints
    even when complete_streaming_response is None.

    This is a regression test for the bug where pass-through endpoints (like vLLM classify)
    would not set standard_logging_object, causing model_max_budget_limiter to raise
    ValueError("standard_logging_payload is required").

    The fix adds an elif branch in async_success_handler to set standard_logging_object
    for pass-through endpoints when complete_streaming_response is None.
    """
    from datetime import datetime
    from unittest.mock import patch

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.utils import StandardPassThroughResponseObject

    # Create a logging object for a pass-through endpoint
    logging_obj = LiteLLMLoggingObj(
        model="unknown",
        messages=[{"role": "user", "content": "test"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="test-call-id",
        function_id="test-function-id",
    )

    # Set up model_call_details with required fields
    logging_obj.model_call_details = {
        "litellm_params": {
            "metadata": {},
            "proxy_server_request": {},
        },
        "litellm_call_id": "test-call-id",
    }

    # Create a pass-through response object (not a ModelResponse)
    result = StandardPassThroughResponseObject(response='{"status": "success"}')

    start_time = datetime.now()
    end_time = datetime.now()

    # Mock the callbacks to avoid actual logging
    with patch.object(logging_obj, "get_combined_callback_list", return_value=[]):
        # Call async_success_handler
        await logging_obj.async_success_handler(
            result=result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=False,
        )

    # Verify that standard_logging_object was set
    assert "standard_logging_object" in logging_obj.model_call_details, (
        "standard_logging_object should be set for pass-through endpoints even when complete_streaming_response is None"
    )
    assert logging_obj.model_call_details["standard_logging_object"] is not None, (
        "standard_logging_object should not be None for pass-through endpoints"
    )

    # Verify that async_complete_streaming_response was set to prevent re-processing
    # This is consistent with the existing code pattern for regular streaming
    assert "async_complete_streaming_response" in logging_obj.model_call_details, (
        "async_complete_streaming_response should be set to prevent re-processing, "
        "consistent with the existing code pattern"
    )
    assert logging_obj.model_call_details["async_complete_streaming_response"] is result, (
        "async_complete_streaming_response should be set to the result"
    )

    # Verify that response_cost is set to None (cost calculation not possible for pass-through)
    # This is consistent with the error handling in the non-pass-through code path
    assert "response_cost" in logging_obj.model_call_details, "response_cost should be set for pass-through endpoints"
    assert logging_obj.model_call_details["response_cost"] is None, (
        "response_cost should be None for pass-through endpoints since "
        "StandardPassThroughResponseObject doesn't have standard usage info"
    )


@pytest.mark.asyncio
async def test_async_success_handler_prevents_reprocessing_for_pass_through_endpoints():
    """
    Test that async_success_handler prevents re-processing for pass-through endpoints
    by setting async_complete_streaming_response, consistent with the existing code pattern.

    This ensures that if async_success_handler is called multiple times (e.g., during
    streaming), it won't re-process the response after the first complete call.
    """
    from datetime import datetime
    from unittest.mock import patch

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.utils import StandardPassThroughResponseObject

    # Create a logging object for a pass-through endpoint
    logging_obj = LiteLLMLoggingObj(
        model="unknown",
        messages=[{"role": "user", "content": "test"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="test-call-id-reprocess",
        function_id="test-function-id-reprocess",
    )

    # Set up model_call_details with required fields
    logging_obj.model_call_details = {
        "litellm_params": {
            "metadata": {},
            "proxy_server_request": {},
        },
        "litellm_call_id": "test-call-id-reprocess",
    }

    result = StandardPassThroughResponseObject(response='{"status": "success"}')
    start_time = datetime.now()
    end_time = datetime.now()

    # Mock the callbacks to avoid actual logging
    with patch.object(logging_obj, "get_combined_callback_list", return_value=[]):
        # First call - should process and set standard_logging_object
        await logging_obj.async_success_handler(
            result=result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=False,
        )

    # Verify first call set the values
    assert "standard_logging_object" in logging_obj.model_call_details
    assert "async_complete_streaming_response" in logging_obj.model_call_details
    first_standard_logging_object = logging_obj.model_call_details["standard_logging_object"]

    # Second call - should return early due to async_complete_streaming_response guard
    with patch.object(logging_obj, "get_combined_callback_list", return_value=[]) as mock_callbacks:
        await logging_obj.async_success_handler(
            result=result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=False,
        )
        # The guard should cause early return, so get_combined_callback_list should not be called
        mock_callbacks.assert_not_called()

    # Verify standard_logging_object wasn't modified by second call
    assert logging_obj.model_call_details["standard_logging_object"] is first_standard_logging_object, (
        "standard_logging_object should not be modified on re-processing"
    )


class _StreamSuccessRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged_contents: list[str | None] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.logged_contents.append(response_obj.choices[0].message.content)


@pytest.mark.asyncio
async def test_async_success_handler_logs_a_completed_stream_only_once():
    recorder: Final = _StreamSuccessRecorder()
    start: Final = dt_object(2026, 1, 1)
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=start,
        litellm_call_id="stream-once",
        function_id="stream-once",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="gpt-4o",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": "stream-once", "metadata": {}},
        custom_llm_provider="openai",
    )

    await logging_obj.async_success_handler(
        result=ModelResponse(
            model="gpt-4o",
            choices=[{"index": 0, "message": {"role": "assistant", "content": "Hello there"}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        ),
        start_time=start,
        end_time=start,
    )
    await logging_obj.async_success_handler(
        result=ModelResponse(
            model="gpt-4o",
            choices=[{"index": 0, "message": {"role": "assistant", "content": "Hello again"}, "finish_reason": "stop"}],
        ),
        start_time=start,
        end_time=start,
    )

    assert recorder.logged_contents == ["Hello there"]
    assert logging_obj.model_call_details["async_complete_streaming_response"].choices[0].message.content == (
        "Hello there"
    )


class _ChunkLogHeldOpenRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.chunk_log_held: Final = asyncio.Event()
        self.release_chunk_log: Final = asyncio.Event()
        self.events: Final[list[tuple[str, object]]] = []  # mutable-ok: records each callback as it fires

    async def async_logging_hook(self, kwargs: dict, result: object, call_type: str) -> tuple[dict, object]:
        if isinstance(result, litellm.ModelResponseStream):
            self.chunk_log_held.set()
            await self.release_chunk_log.wait()
        return kwargs, result

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: dt_object, end_time: dt_object
    ) -> None:
        self.events.append(("success", type(response_obj).__name__))

    async def async_log_stream_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: dt_object, end_time: dt_object
    ) -> None:
        self.events.append(("stream", type(response_obj).__name__))


async def _log_a_chunk_held_open_across_the_stream_end(
    holder: _ChunkLogHeldOpenRecorder, callbacks: Sequence[object]
) -> None:
    start: Final = dt_object(2026, 1, 1)
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=start,
        litellm_call_id="chunk-race",
        function_id="chunk-race",
        dynamic_async_success_callbacks=list(callbacks),
    )
    logging_obj.update_environment_variables(
        model="gpt-4o",
        user="chunk-race-user",
        optional_params={},
        litellm_params={"litellm_call_id": "chunk-race", "metadata": {}},
        custom_llm_provider="openai",
    )

    chunk_log: Final = asyncio.create_task(
        logging_obj.async_success_handler(
            result=litellm.ModelResponseStream(model="gpt-4o", choices=[{"index": 0, "delta": {"content": "Hello"}}]),
            start_time=start,
            end_time=start,
        )
    )
    await holder.chunk_log_held.wait()
    await logging_obj.async_success_handler(
        result=ModelResponse(
            model="gpt-4o",
            choices=[{"index": 0, "message": {"role": "assistant", "content": "Hello there"}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        ),
        start_time=start,
        end_time=start,
    )
    holder.release_chunk_log.set()
    await chunk_log


@pytest.mark.asyncio
async def test_a_chunk_log_racing_the_stream_end_logs_a_stream_event_not_a_second_success():
    from litellm.integrations.shadow_eval_logger import ShadowEvalLogger

    recorder: Final = _ChunkLogHeldOpenRecorder()

    class ShadowEvalSuccessRecorder(ShadowEvalLogger):
        async def async_log_success_event(
            self,
            kwargs: Mapping[str, object],
            response_obj: object,
            start_time: object,
            end_time: object,
            *,
            guardrail_snapshot: object = None,
        ) -> None:
            recorder.events.append(("shadow", type(response_obj).__name__))

    async def log_success_function(
        kwargs: Mapping[str, object], response_obj: object, start_time: dt_object, end_time: dt_object
    ) -> None:
        recorder.events.append(("function", type(response_obj).__name__))

    await _log_a_chunk_held_open_across_the_stream_end(
        recorder, callbacks=(recorder, ShadowEvalSuccessRecorder(), log_success_function)
    )

    assert recorder.events == [
        ("success", "ModelResponse"),
        ("shadow", "ModelResponse"),
        ("function", "ModelResponse"),
        ("stream", "ModelResponseStream"),
    ]


class _StringCallbackIntegrationRecorder:
    def __init__(self) -> None:
        self.events: Final[list[str]] = []  # mutable-ok: records each delivery as it fires

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: dt_object, end_time: dt_object
    ) -> None:
        self.events.append("success")

    async def async_log_stream_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: dt_object, end_time: dt_object
    ) -> None:
        self.events.append("stream")

    async def async_log_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: dt_object,
        end_time: dt_object,
        print_verbose: Callable[..., object],
    ) -> None:
        self.events.append("success")


@pytest.mark.parametrize(
    ("callback", "integration_global", "expected_events"),
    [("openmeter", "openMeterLogger", ["success", "stream"]), ("dynamodb", "dynamoLogger", ["success"])],
)
@pytest.mark.asyncio
async def test_a_chunk_log_racing_the_stream_end_sends_a_string_callback_integration_one_success(
    monkeypatch: pytest.MonkeyPatch, callback: str, integration_global: str, expected_events: Sequence[str]
):
    integration: Final = _StringCallbackIntegrationRecorder()
    monkeypatch.setattr(litellm_logging, integration_global, integration)
    monkeypatch.setattr(litellm, "_async_success_callback", [callback])
    holder: Final = _ChunkLogHeldOpenRecorder()

    await _log_a_chunk_held_open_across_the_stream_end(holder, callbacks=(holder,))

    assert integration.events == expected_events


class _SyncChunkLogHeldOpen(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.chunk_log_held: Final = threading.Event()
        self.release_chunk_log: Final = threading.Event()

    def logging_hook(self, kwargs: dict, result: object, call_type: str) -> tuple[dict, object]:
        if not self.chunk_log_held.is_set():
            self.chunk_log_held.set()
            _ = self.release_chunk_log.wait(timeout=10)
        return kwargs, result


class _SyncStringCallbackIntegrationRecorder:
    def __init__(self) -> None:
        self.logged_responses: Final[list[str]] = []  # mutable-ok: records each delivery as it fires

    def log_event(self, *, response_obj: object, **_: object) -> None:
        self.logged_responses.append(type(response_obj).__name__)

    def log_success(self, *, response_obj: object, **_: object) -> None:
        self.logged_responses.append(type(response_obj).__name__)


def _log_a_sync_chunk_held_open_across_the_stream_end() -> None:
    holder: Final = _SyncChunkLogHeldOpen()
    start: Final = dt_object(2026, 1, 1)
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=start,
        litellm_call_id="sync-chunk-race",
        function_id="sync-chunk-race",
        dynamic_success_callbacks=[holder],
    )
    logging_obj.update_environment_variables(
        model="gpt-4o",
        user="sync-chunk-race-user",
        optional_params={},
        litellm_params={"litellm_call_id": "sync-chunk-race", "metadata": {}},
        custom_llm_provider="openai",
    )
    logging_obj.pre_call(input=[{"role": "user", "content": "hi"}], api_key="sk-test")

    chunk_log: Final = threading.Thread(
        target=logging_obj.success_handler,
        kwargs={
            "result": litellm.ModelResponseStream(
                model="gpt-4o", choices=[{"index": 0, "delta": {"content": "Hello"}}]
            ),
            "start_time": start,
            "end_time": start,
        },
    )
    chunk_log.start()
    assert holder.chunk_log_held.wait(timeout=10)
    logging_obj.success_handler(
        result=ModelResponse(
            model="gpt-4o",
            choices=[{"index": 0, "message": {"role": "assistant", "content": "Hello there"}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        ),
        start_time=start,
        end_time=start,
    )
    holder.release_chunk_log.set()
    chunk_log.join(timeout=10)


@pytest.mark.parametrize(
    ("callback", "integration_global"),
    [
        ("logfire", "logfireLogger"),
        ("lunary", "lunaryLogger"),
        ("helicone", "heliconeLogger"),
        ("s3", "s3Logger"),
        ("athina", "athinaLogger"),
        ("promptlayer", "promptLayerLogger"),
        ("wandb", "weightsBiasesLogger"),
        ("traceloop", "traceloopLogger"),
    ],
)
@pytest.mark.parametrize("message_logging_off", [False, True])
def test_a_sync_chunk_log_racing_the_stream_end_sends_a_string_callback_integration_one_success(
    monkeypatch: pytest.MonkeyPatch, callback: str, integration_global: str, message_logging_off: bool
):
    integration: Final = _SyncStringCallbackIntegrationRecorder()
    monkeypatch.setattr(litellm_logging, integration_global, integration, raising=False)
    monkeypatch.setattr(litellm, "success_callback", [callback])
    monkeypatch.setattr(litellm, "turn_off_message_logging", message_logging_off)

    _log_a_sync_chunk_held_open_across_the_stream_end()

    assert integration.logged_responses == ["ModelResponse"]


@pytest.mark.parametrize("message_logging_off", [False, True])
def test_a_sync_chunk_log_racing_the_stream_end_calls_a_success_callback_function_once(
    monkeypatch: pytest.MonkeyPatch, message_logging_off: bool
):
    calls: Final[list[tuple[str, object]]] = []  # mutable-ok: records each call as it fires

    def track_cost_callback(
        kwargs: Mapping[str, object], completion_response: object, start_time: dt_object, end_time: dt_object
    ) -> None:
        calls.append((type(completion_response).__name__, kwargs.get("complete_streaming_response") is not None))

    monkeypatch.setattr(litellm, "success_callback", [track_cost_callback])
    monkeypatch.setattr(litellm, "turn_off_message_logging", message_logging_off)

    _log_a_sync_chunk_held_open_across_the_stream_end()

    assert calls == [("ModelResponse", True)]


def test_a_sync_file_content_stream_calls_a_success_callback_function_once(monkeypatch: pytest.MonkeyPatch):
    calls: Final[list[str]] = []  # mutable-ok: records each call as it fires

    def track_file_download(
        kwargs: Mapping[str, object], completion_response: object, start_time: dt_object, end_time: dt_object
    ) -> None:
        calls.append(type(completion_response).__name__)

    monkeypatch.setattr(litellm, "success_callback", [track_file_download])
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[],
        stream=True,
        call_type="file_content",
        start_time=dt_object(2026, 1, 1),
        litellm_call_id="sync-file-stream",
        function_id="sync-file-stream",
    )
    logging_obj.update_environment_variables(
        model="gpt-4o", user=None, optional_params={}, litellm_params={"litellm_call_id": "sync-file-stream"}
    )
    stream: Final = FileContentStreamingResponse(
        stream_iterator=iter([b"a", b"b"]),
        file_id="file-1",
        model="gpt-4o",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
    )

    assert b"".join(stream) == b"ab"
    assert calls == ["dict"]


class _InlineExecutor:
    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        future: Final[Future[object]] = Future()
        future.set_result(fn(*args, **kwargs))
        return future


@pytest.mark.parametrize("stream_options", [None, {"include_usage": True}])
def test_a_sync_stream_whose_response_builder_fails_calls_a_success_callback_function_once(
    monkeypatch: pytest.MonkeyPatch, stream_options: Mapping[str, bool] | None
):
    calls: Final[list[str]] = []  # mutable-ok: records each call as it fires

    def track_cost(
        kwargs: Mapping[str, object], completion_response: object, start_time: dt_object, end_time: dt_object
    ) -> None:
        calls.append(type(completion_response).__name__)

    def fail_to_build(**_: object) -> None:
        raise ValueError("assembly failed")

    monkeypatch.setattr(streaming_handler, "executor", _InlineExecutor())
    monkeypatch.setattr(litellm, "stream_chunk_builder", fail_to_build)
    monkeypatch.setattr(litellm, "success_callback", [track_cost])

    stream: Final = litellm.completion(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="Hello there, how are you today?",
        stream=True,
        stream_options=stream_options,
    )
    assert isinstance(stream, litellm.CustomStreamWrapper)
    for _ in stream:
        pass

    assert calls == ["ModelResponseStream"]


def test_stream_end_success_handler_sends_a_chunk_to_a_string_callback_integration_once(
    monkeypatch: pytest.MonkeyPatch,
):
    integration: Final = _SyncStringCallbackIntegrationRecorder()
    monkeypatch.setattr(litellm_logging, "promptLayerLogger", integration, raising=False)
    monkeypatch.setattr("litellm.utils.callback_list", ["promptlayer"])
    monkeypatch.setattr(litellm, "success_callback", ["promptlayer"])
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=dt_object(2026, 1, 1),
        litellm_call_id="stream-end",
        function_id="stream-end",
    )
    logging_obj.update_environment_variables(
        model="gpt-4o", user=None, optional_params={}, litellm_params={"litellm_call_id": "stream-end"}
    )

    logging_obj.stream_end_success_handler(ModelResponseStream(), None)

    assert integration.logged_responses == ["ModelResponseStream"]


@pytest.mark.parametrize(
    ("callback", "integration_global"),
    [
        ("promptlayer", "promptLayerLogger"),
        ("athina", "athinaLogger"),
        ("wandb", "weightsBiasesLogger"),
        ("traceloop", "traceloopLogger"),
    ],
)
@pytest.mark.asyncio
async def test_an_async_stream_whose_response_builder_fails_sends_a_string_callback_integration_one_success(
    monkeypatch: pytest.MonkeyPatch, callback: str, integration_global: str
):
    integration: Final = _SyncStringCallbackIntegrationRecorder()

    def fail_to_build(**_: object) -> None:
        raise ValueError("assembly failed")

    monkeypatch.setattr(litellm_logging, integration_global, integration, raising=False)
    monkeypatch.setattr("litellm.utils.callback_list", [callback])
    monkeypatch.setattr(thread_pool_executor, "executor", _InlineExecutor())
    monkeypatch.setattr(litellm, "stream_chunk_builder", fail_to_build)
    monkeypatch.setattr(litellm, "success_callback", [callback])

    stream: Final = await litellm.acompletion(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="Hello there, how are you today?",
        stream=True,
    )
    assert isinstance(stream, litellm.CustomStreamWrapper)
    async for _ in stream:
        pass
    await stream.logging_obj.stream_success_logged()

    assert integration.logged_responses == ["ModelResponseStream"]


@pytest.mark.asyncio
async def test_async_success_handler_sets_standard_logging_object_for_streaming_pass_through():
    """
    Test that async_success_handler sets standard_logging_object for streaming
    pass-through endpoints when the response cannot be parsed into a ModelResponse.

    This covers the case where streaming pass-through endpoints for unknown providers
    return a StandardPassThroughResponseObject instead of a ModelResponse.
    """
    from datetime import datetime
    from unittest.mock import patch

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.utils import StandardPassThroughResponseObject

    # Create a logging object for a streaming pass-through endpoint
    logging_obj = LiteLLMLoggingObj(
        model="unknown",
        messages=[{"role": "user", "content": "test"}],
        stream=True,  # Streaming request
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="test-call-id-streaming",
        function_id="test-function-id-streaming",
    )

    # Set up model_call_details with required fields
    logging_obj.model_call_details = {
        "litellm_params": {
            "metadata": {},
            "proxy_server_request": {},
        },
        "litellm_call_id": "test-call-id-streaming",
    }

    # Create a pass-through response object (simulating unparseable streaming response)
    result = StandardPassThroughResponseObject(response='data: {"chunk": 1}\ndata: {"chunk": 2}\ndata: [DONE]')

    start_time = datetime.now()
    end_time = datetime.now()

    # Mock the callbacks to avoid actual logging
    with patch.object(logging_obj, "get_combined_callback_list", return_value=[]):
        # Call async_success_handler
        await logging_obj.async_success_handler(
            result=result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=False,
        )

    # Verify that standard_logging_object was set
    assert "standard_logging_object" in logging_obj.model_call_details, (
        "standard_logging_object should be set for streaming pass-through endpoints "
        "even when the response cannot be parsed into a ModelResponse"
    )
    assert logging_obj.model_call_details["standard_logging_object"] is not None, (
        "standard_logging_object should not be None for streaming pass-through endpoints"
    )


def test_get_error_information_error_code_priority():
    """
    Test get_error_information prioritizes 'code' attribute over 'status_code' attribute
    and handles edge cases like empty strings and "None" string values.
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Test case 1: Exception with 'code' attribute (ProxyException style)
    class ProxyException(Exception):
        def __init__(self, code, message):
            self.code = code
            self.message = message
            super().__init__(message)

    proxy_exception = ProxyException(code="500", message="Internal Server Error")
    result = StandardLoggingPayloadSetup.get_error_information(proxy_exception)
    assert result["error_code"] == "500"
    assert result["error_class"] == "ProxyException"

    # Test case 2: Exception with 'status_code' attribute (LiteLLM style)
    class LiteLLMException(Exception):
        def __init__(self, status_code, message):
            self.status_code = status_code
            self.message = message
            super().__init__(message)

    litellm_exception = LiteLLMException(status_code=429, message="Rate limit exceeded")
    result = StandardLoggingPayloadSetup.get_error_information(litellm_exception)
    assert result["error_code"] == "429"
    assert result["error_class"] == "LiteLLMException"

    # Test case 3: Exception with both 'code' and 'status_code' - should prefer 'code'
    class BothAttributesException(Exception):
        def __init__(self, code, status_code, message):
            self.code = code
            self.status_code = status_code
            self.message = message
            super().__init__(message)

    both_exception = BothAttributesException(code="400", status_code=500, message="Bad Request")
    result = StandardLoggingPayloadSetup.get_error_information(both_exception)
    assert result["error_code"] == "400"  # Should prefer 'code' over 'status_code'

    # Test case 4: Exception with 'code' as empty string - should fall back to 'status_code'
    empty_code_exception = BothAttributesException(code="", status_code=404, message="Not Found")
    result = StandardLoggingPayloadSetup.get_error_information(empty_code_exception)
    assert result["error_code"] == "404"  # Should fall back to status_code

    # Test case 5: Exception with 'code' as "None" string - should fall back to 'status_code'
    none_string_exception = BothAttributesException(code="None", status_code=503, message="Service Unavailable")
    result = StandardLoggingPayloadSetup.get_error_information(none_string_exception)
    assert result["error_code"] == "503"  # Should fall back to status_code

    # Test case 6: Exception with 'code' as None - should fall back to 'status_code'
    none_code_exception = BothAttributesException(code=None, status_code=401, message="Unauthorized")
    result = StandardLoggingPayloadSetup.get_error_information(none_code_exception)
    assert result["error_code"] == "401"  # Should fall back to status_code

    # Test case 7: Exception with neither 'code' nor 'status_code' - should return empty string
    class NoCodeException(Exception):
        def __init__(self, message):
            self.message = message
            super().__init__(message)

    no_code_exception = NoCodeException(message="Generic error")
    result = StandardLoggingPayloadSetup.get_error_information(no_code_exception)
    assert result["error_code"] == ""
    assert result["error_class"] == "NoCodeException"


def test_get_error_information_prefers_message_attribute_over_str():
    """
    Regression for empty-error_message-in-spend-logs.

    ProxyException sets `self.message` but does NOT call
    `super().__init__(message)` nor define `__str__`, so `str(exc)`
    returns the empty string. Before the fix, get_error_information
    used `str(original_exception)` and silently stripped the
    human-readable message from spend_logs.metadata.error_information,
    making dashboard "LLM Failure" rows un-triagable.

    Asserts the `.message` attribute is consulted first.
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    # Simulate a ProxyException-shaped exception: .message set, but
    # super().__init__() NOT called and no __str__ override.
    class ProxyExceptionLike(Exception):
        def __init__(self, message, code):
            self.message = str(message)
            self.code = str(code)
            # NOTE: deliberately NOT calling super().__init__(message)

    msg = "Authentication Error, Invalid proxy server token passed. key=..."
    exc = ProxyExceptionLike(message=msg, code=401)

    # Sanity check: this exception type's str() really is empty
    assert str(exc) == "", (
        "Test premise broken — bare-base Exception now returns message; "
        "review whether ProxyException fix landed at the class level instead"
    )

    result = StandardLoggingPayloadSetup.get_error_information(exc)
    assert result["error_message"] == msg, f"expected message from .message attribute, got {result['error_message']!r}"
    assert result["error_code"] == "401"
    assert result["error_class"] == "ProxyExceptionLike"


def test_get_error_information_budget_exceeded_structured_fields():
    """
    Regression for LIT-4458: a budget-rejected request's failure
    StandardLoggingPayload must identify WHICH budget blocked the call
    as structured fields, not only inside the free-text error_str
    ("ExceededBudget: User=... over budget. Spend=..., Budget=...").

    Asserts get_error_information copies entity_type / entity_id /
    max_budget / current_cost off BudgetExceededError into
    error_budget_entity_type / error_budget_entity_id /
    error_budget_limit / error_budget_spend, and leaves all four None
    for non-budget exceptions.
    """
    from litellm.exceptions import BudgetExceededError
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    exc = BudgetExceededError(
        current_cost=3.4e-05,
        max_budget=1e-06,
        message="ExceededBudget: User=repro-user over budget. Spend=3.4e-05, Budget=1e-06",
        entity_type="user",
        entity_id="repro-user",
    )

    result = StandardLoggingPayloadSetup.get_error_information(exc)
    assert result["error_budget_entity_type"] == "user"
    assert result["error_budget_entity_id"] == "repro-user"
    assert result["error_budget_limit"] == 1e-06
    assert result["error_budget_spend"] == 3.4e-05
    assert result["error_code"] == "422"
    assert result["error_class"] == "BudgetExceededError"
    assert result["error_rate_limit_type"] == "budget"

    legacy_exc = BudgetExceededError(current_cost=2.0, max_budget=1.0)
    legacy_result = StandardLoggingPayloadSetup.get_error_information(legacy_exc)
    assert legacy_result["error_budget_entity_type"] is None
    assert legacy_result["error_budget_entity_id"] is None
    assert legacy_result["error_budget_limit"] == 1.0
    assert legacy_result["error_budget_spend"] == 2.0

    non_budget_result = StandardLoggingPayloadSetup.get_error_information(ValueError("boom"))
    assert non_budget_result["error_budget_entity_type"] is None
    assert non_budget_result["error_budget_entity_id"] is None
    assert non_budget_result["error_budget_limit"] is None
    assert non_budget_result["error_budget_spend"] is None


def test_get_error_information_preserves_explicit_empty_message():
    """
    An exception that deliberately sets `.message = ""` must surface
    the empty string verbatim, not fall through to `str(exc)`.

    Regression for greptile P2 finding on PR #30381: a truthiness
    check (`if message_attr:`) would silently mask an explicit empty
    message and substitute `str(original_exception)` — which for
    ProxyException-shaped objects is also empty, but for plain
    `Exception("boom")` would inject the wrong string and corrupt
    the error_information signal.
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    class ProxyExceptionLike(Exception):
        def __init__(self, message, code):
            self.message = message
            self.code = str(code)
            super().__init__("unrelated-args-summary")

    exc = ProxyExceptionLike(message="", code=500)
    result = StandardLoggingPayloadSetup.get_error_information(exc)
    assert result["error_message"] == "", (
        f"explicit empty .message must survive verbatim; got {result['error_message']!r}"
    )


def test_get_error_information_falls_back_to_str_when_no_message_attr():
    """
    Plain Exception (no `.message` attr) must still produce a useful
    error_message via str(exc), preserving prior behavior for
    non-litellm exception types.
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    exc = ValueError("boom")
    result = StandardLoggingPayloadSetup.get_error_information(exc)
    assert result["error_message"] == "boom"
    assert result["error_class"] == "ValueError"


def test_get_error_information_records_the_cooled_deployments_of_a_router_refusal():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
    from litellm.types.router import RouterRateLimitError
    from litellm.types.utils import CooldownDeploymentInfo

    cooled: Final = (
        CooldownDeploymentInfo(model_id="refused-1", api_base="https://first.example/v1"),
        CooldownDeploymentInfo(model_id="refused-2", api_base=None),
    )
    refusal: Final = RouterRateLimitError(
        model="refused",
        cooldown_time=60,
        enable_pre_call_checks=False,
        cooldown_list=["refused-1", "refused-2", "neighbour-1"],
        model_ids=("refused-1", "refused-2"),
        cooldown_deployments=cooled,
    )

    result: Final = StandardLoggingPayloadSetup.get_error_information(refusal)
    assert (result["error_class"], result["error_code"], result["error_cooldown_deployments"]) == (
        "RouterRateLimitError",
        "429",
        cooled,
    ), result
    provider_429: Final = litellm.RateLimitError("scripted 429", "openai", "gpt-5.4")
    assert StandardLoggingPayloadSetup.get_error_information(provider_429)["error_cooldown_deployments"] is None


def test_get_error_information_handles_a_router_refusal_subclass_that_skips_its_init():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
    from litellm.types.router import RouterRateLimitError

    class PluginRefusal(RouterRateLimitError):
        def __init__(self, message: str) -> None:
            ValueError.__init__(self, message)

    result: Final = StandardLoggingPayloadSetup.get_error_information(PluginRefusal("plugin refused"))
    assert (result["error_class"], result["error_code"], result["error_cooldown_deployments"]) == (
        "PluginRefusal",
        "429",
        None,
    ), result


# ──────────────────────────────────────────────────────────────────────
# Tests for _get_assembled_streaming_response non-streaming early return
# ──────────────────────────────────────────────────────────────────────


def _make_logging_obj(stream: bool) -> LitellmLogging:
    return LitellmLogging(
        model="openai/codex-mini-latest",
        messages=[{"role": "user", "content": "Hey"}],
        stream=stream,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="test-123",
        function_id="test-fn",
    )


def test_get_response_ms_measures_a_float_start_time_against_a_datetime_end_time():
    """The files paths construct the logging object with ``time.time()`` while the success
    handler stamps a datetime end, and the per-second cost path reads this window."""
    logging_obj = _make_logging_obj(stream=False)
    logging_obj.update_environment_variables(
        model="openai/codex-mini-latest", user="", optional_params={}, litellm_params={}
    )
    start_seconds = logging_obj.model_call_details["start_time"]
    assert isinstance(start_seconds, float)
    logging_obj.model_call_details["end_time"] = datetime.datetime.fromtimestamp(start_seconds + 1.5)

    assert logging_obj.get_response_ms() == pytest.approx(1500)


def test_get_assembled_streaming_response_returns_none_for_non_streaming():
    """Non-streaming requests should return None so the streaming block is skipped."""
    import datetime

    logging_obj = _make_logging_obj(stream=False)
    result = ModelResponse(id="resp-1", choices=[], model="test")
    assembled = logging_obj._get_assembled_streaming_response(
        result=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
        is_async=True,
        streaming_chunks=[],
    )
    assert assembled is None


def test_get_assembled_streaming_response_returns_result_for_streaming():
    """Streaming requests should return the ModelResponse for further processing."""
    import datetime

    logging_obj = _make_logging_obj(stream=True)
    result = ModelResponse(id="resp-1", choices=[], model="test")
    assembled = logging_obj._get_assembled_streaming_response(
        result=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
        is_async=True,
        streaming_chunks=[],
    )
    assert assembled is result


def test_streaming_success_handler_includes_vertex_ai_metadata_in_standard_logging():
    """Assembled streaming responses should include Vertex AI metadata in logging payload."""
    import datetime

    from litellm.types.utils import Choices, Message

    logging_obj = _make_logging_obj(stream=True)
    grounding_metadata = [{"webSearchQueries": ["weather in SF"]}]
    url_context_metadata = [{"urlMetadata": [{"retrievedUrl": "https://example.com"}]}]
    result = ModelResponse(
        id="resp-1",
        choices=[
            Choices(
                index=0,
                message=Message(role="assistant", content="hello"),
                finish_reason="stop",
            )
        ],
        model="gemini-2.5-flash",
    )
    setattr(result, "vertex_ai_grounding_metadata", grounding_metadata)
    setattr(result, "vertex_ai_url_context_metadata", url_context_metadata)
    result._hidden_params["vertex_ai_grounding_metadata"] = grounding_metadata
    result._hidden_params["vertex_ai_url_context_metadata"] = url_context_metadata

    start = datetime.datetime.now()
    end = datetime.datetime.now()
    logging_obj.success_handler(result=result, start_time=start, end_time=end)

    payload = logging_obj.model_call_details.get("standard_logging_object")
    assert payload is not None
    assert payload["response"]["vertex_ai_grounding_metadata"] == grounding_metadata
    assert payload["response"]["vertex_ai_url_context_metadata"] == url_context_metadata


def test_get_assembled_streaming_response_returns_none_for_non_streaming_text_completion():
    """Non-streaming TextCompletionResponse should also return None."""
    import datetime

    logging_obj = _make_logging_obj(stream=False)
    result = TextCompletionResponse(id="resp-1", choices=[], model="test")
    assembled = logging_obj._get_assembled_streaming_response(
        result=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
        is_async=True,
        streaming_chunks=[],
    )
    assert assembled is None


@pytest.mark.asyncio
async def test_non_streaming_computes_standard_logging_object_once():
    """
    Non-streaming acompletion should call get_standard_logging_object_payload
    exactly once, not twice.
    """
    import asyncio

    import litellm

    with patch.object(
        litellm.litellm_core_utils.litellm_logging,
        "get_standard_logging_object_payload",
    ) as mock_payload:
        await litellm.acompletion(
            max_tokens=100,
            messages=[{"role": "user", "content": "Hey"}],
            model="openai/codex-mini-latest",
            mock_response="Hello, world!",
        )
        await asyncio.sleep(1)
        assert mock_payload.call_count == 1


@pytest.mark.asyncio
async def test_emit_standard_logging_payload_called_for_non_streaming():
    """
    emit_standard_logging_payload should still be called for non-streaming
    requests (moved from the streaming block to _process_hidden_params_and_response_cost).
    """
    import asyncio

    import litellm

    with patch.object(
        litellm.litellm_core_utils.litellm_logging,
        "emit_standard_logging_payload",
    ) as mock_emit:
        await litellm.acompletion(
            max_tokens=100,
            messages=[{"role": "user", "content": "Hey"}],
            model="openai/codex-mini-latest",
            mock_response="Hello, world!",
        )
        await asyncio.sleep(1)
        assert mock_emit.call_count >= 1


@pytest.mark.asyncio
async def test_async_success_handler_preserves_response_cost_for_pass_through_endpoints():
    """Regression test: PR #19887 added a pass-through branch in async_success_handler
    that unconditionally set response_cost=None, overwriting costs already calculated
    by pass-through handlers (Gemini/Vertex)."""
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.utils import ModelResponse, Usage

    logging_obj = LiteLLMLoggingObj(
        model="gemini-2.5-flash-lite",
        messages=[{"role": "user", "content": "test"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="test-call-id-cost",
        function_id="test-function-id-cost",
    )

    # Simulate what pass-through handlers do: pre-calculate response_cost
    logging_obj.model_call_details = {
        "litellm_params": {"metadata": {}, "proxy_server_request": {}},
        "litellm_call_id": "test-call-id-cost",
        "response_cost": 0.0000047,  # Pre-calculated by pass-through handler
        "custom_llm_provider": "gemini",
    }

    result = ModelResponse(
        id="test-response",
        model="gemini-2.5-flash-lite",
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    start_time = datetime.now()
    end_time = datetime.now()

    with patch.object(logging_obj, "get_combined_callback_list", return_value=[]):
        await logging_obj.async_success_handler(
            result=result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=False,
        )

    # response_cost must be preserved, not overwritten to None
    assert logging_obj.model_call_details.get("response_cost") is not None
    assert logging_obj.model_call_details["response_cost"] > 0

    # standard_logging_object should also have the cost
    slo = logging_obj.model_call_details.get("standard_logging_object")
    assert slo is not None
    assert slo["response_cost"] > 0


def test_process_hidden_params_recalculates_cost_after_failure_handler_zero():
    """
    Regression: PR #21844 preserved response_cost=0 set by failure_handler on failed
    router retry attempts, so a later successful response with usage logged $0 spend.
    """
    from datetime import datetime

    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.utils import ModelResponse, Usage

    logging_obj = LiteLLMLoggingObj(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="test-retry-zero-cost",
        function_id="test-retry-zero-cost",
    )
    logging_obj.model_call_details["litellm_params"] = {"model": "openai/gpt-4o-mini"}
    logging_obj.optional_params = {}

    err = litellm.RateLimitError(
        message="rate limit",
        llm_provider="openai",
        model="openai/gpt-4o-mini",
    )
    for _ in range(2):
        logging_obj._failure_handler_helper_fn(
            exception=err,
            traceback_exception="",
            start_time=datetime.now(),
            end_time=datetime.now(),
        )
    assert logging_obj.model_call_details.get("response_cost") == 0

    result = ModelResponse(
        id="success",
        choices=[{"message": {"role": "assistant", "content": "ok"}}],
        usage=Usage(prompt_tokens=9698, completion_tokens=30, total_tokens=9728),
    )
    logging_obj._process_hidden_params_and_response_cost(result, datetime.now(), datetime.now())

    cost = logging_obj.model_call_details.get("response_cost")
    assert cost is not None and cost > 0
    slo = logging_obj.model_call_details.get("standard_logging_object") or {}
    assert slo.get("response_cost", 0) > 0


@pytest.mark.parametrize("reported_cost", [0.0, 0.37])
@pytest.mark.parametrize("cache_hit", [False, True])
def test_provider_reported_cost_reaches_metadata_and_spend(reported_cost: float, cache_hit: bool) -> None:
    started: Final = datetime_standard_logging(2026, 1, 1)
    logging_obj: Final = LitellmLogging(
        model="native-test",
        messages=[{"role": "user", "content": "test"}],
        stream=False,
        call_type="anthropic_messages",
        start_time=started,
        litellm_call_id="reported-cost",
        function_id="reported-cost",
    )
    logging_obj.update_from_kwargs(kwargs={}, optional_params={})
    logging_obj._provider_reported_cost = reported_cost
    logging_obj.model_call_details.update({"cache_hit": cache_hit, "litellm_params": {}})
    response: Final = ModelResponse(
        id="reported-cost",
        model="native-test",
        choices=[{"message": {"role": "assistant", "content": "ok"}}],
    )
    expected: Final = 0.0 if cache_hit else reported_cost
    assert logging_obj.response_cost_calculator(response) == expected
    logging_obj._process_hidden_params_and_response_cost(response, started, started)
    assert logging_obj.model_call_details["response_cost"] == expected
    assert logging_obj.model_call_details["standard_logging_object"]["response_cost"] == expected


@pytest.mark.parametrize("pricing_policy", ["reported", "custom", "base"])
@pytest.mark.parametrize("reported_cost", [None, 0.0, 0.37])
@pytest.mark.parametrize("additional_cost", [0.0, 0.12])
@pytest.mark.parametrize("cache_hit", [False, True])
@pytest.mark.parametrize("custom_pricing_overrides_provider_returned_cost", [False, True])
def test_reported_cost_respects_configured_pricing_and_additional_charges(
    monkeypatch: pytest.MonkeyPatch,
    custom_pricing_overrides_provider_returned_cost: bool,
    pricing_policy: Literal["reported", "custom", "base"],
    reported_cost: float | None,
    additional_cost: float,
    cache_hit: bool,
) -> None:
    monkeypatch.setattr(
        litellm, "custom_pricing_overrides_provider_returned_cost", custom_pricing_overrides_provider_returned_cost
    )
    pricing_model: Final = "anthropic/reported-cost-pricing-test"
    input_rate: Final = 0.002
    output_rate: Final = 0.004
    prompt_tokens: Final = 10
    completion_tokens: Final = 5
    monkeypatch.setitem(
        litellm.model_cost,
        pricing_model,
        {"input_cost_per_token": input_rate, "output_cost_per_token": output_rate, "litellm_provider": "anthropic"},
    )
    started: Final = datetime_standard_logging(2026, 1, 1)
    logging_obj: Final = LitellmLogging(
        model=pricing_model,
        messages=[{"role": "user", "content": "test"}],
        stream=False,
        call_type="anthropic_messages",
        start_time=started,
        litellm_call_id="reported-cost-pricing",
        function_id="reported-cost-pricing",
    )
    logging_obj.update_from_kwargs(
        kwargs={},
        optional_params={"provider_reported_cost": 0.0, "_provider_reported_cost": 0.0},
        litellm_params={
            **({"base_model": pricing_model} if pricing_policy == "base" else {}),
            "metadata": {
                "model_info": {
                    "id": pricing_model,
                    **(
                        {"input_cost_per_token": input_rate, "output_cost_per_token": output_rate}
                        if pricing_policy == "custom"
                        else {}
                    ),
                }
            },
        },
    )
    logging_obj.model_call_details.update({"additional_response_cost": additional_cost, "cache_hit": cache_hit})
    logging_obj._provider_reported_cost = reported_cost
    response: Final = ModelResponse(
        model=pricing_model,
        choices=[{"message": {"role": "assistant", "content": "ok"}}],
        usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )
    reported_cost_wins: Final = pricing_policy == "reported" or (
        pricing_policy == "custom" and not custom_pricing_overrides_provider_returned_cost
    )
    base_cost: Final = (
        reported_cost
        if reported_cost_wins and reported_cost is not None
        else prompt_tokens * input_rate + completion_tokens * output_rate
    )
    expected: Final = 0.0 if cache_hit else base_cost + additional_cost
    assert logging_obj.response_cost_calculator(response) == pytest.approx(expected)
    logging_obj._process_hidden_params_and_response_cost(response, started, started)
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(expected)
    assert logging_obj.model_call_details["standard_logging_object"]["response_cost"] == pytest.approx(expected)


def test_process_hidden_params_preserves_zero_cost_in_hidden_params():
    """Pass-through handlers often set response_cost on result._hidden_params (including 0)."""
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.utils import ModelResponse, Usage

    logging_obj = LiteLLMLoggingObj(
        model="gemini-2.5-flash-lite",
        messages=[{"role": "user", "content": "test"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="test-hidden-zero-cost",
        function_id="test-hidden-zero-cost",
    )
    logging_obj.model_call_details["litellm_params"] = {"model": "gemini-2.5-flash-lite"}
    logging_obj.optional_params = {}

    result = ModelResponse(
        id="batch-pending",
        choices=[{"message": {"role": "assistant", "content": "pending"}}],
        usage=Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
    )
    result._hidden_params = {"response_cost": 0.0}

    logging_obj._process_hidden_params_and_response_cost(result, datetime.now(), datetime.now())

    assert logging_obj.model_call_details.get("response_cost") == 0.0
    slo = logging_obj.model_call_details.get("standard_logging_object") or {}
    assert slo.get("response_cost") == 0.0


def test_process_hidden_params_uses_hidden_params_cost_after_failure_handler_zero():
    """After retry failures pin model_call_details to 0, success cost on _hidden_params wins."""
    from datetime import datetime

    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.utils import ModelResponse, Usage

    logging_obj = LiteLLMLoggingObj(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="test-retry-hidden-cost",
        function_id="test-retry-hidden-cost",
    )
    logging_obj.model_call_details["litellm_params"] = {"model": "openai/gpt-4o-mini"}
    logging_obj.optional_params = {}

    err = litellm.RateLimitError(
        message="rate limit",
        llm_provider="openai",
        model="openai/gpt-4o-mini",
    )
    for _ in range(2):
        logging_obj._failure_handler_helper_fn(
            exception=err,
            traceback_exception="",
            start_time=datetime.now(),
            end_time=datetime.now(),
        )
    assert logging_obj.model_call_details.get("response_cost") == 0

    passthrough_cost = 0.00042
    result = ModelResponse(
        id="success",
        choices=[{"message": {"role": "assistant", "content": "ok"}}],
        usage=Usage(prompt_tokens=9698, completion_tokens=30, total_tokens=9728),
    )
    result._hidden_params = {"response_cost": passthrough_cost}

    logging_obj._process_hidden_params_and_response_cost(result, datetime.now(), datetime.now())

    assert logging_obj.model_call_details.get("response_cost") == passthrough_cost
    slo = logging_obj.model_call_details.get("standard_logging_object") or {}
    assert slo.get("response_cost") == passthrough_cost


def test_function_setup_litellm_metadata_populates_metadata():
    """
    Test that function_setup() properly handles litellm_metadata (used by /v1/messages,
    /batches, /responses, /files endpoints) and populates litellm_params["metadata"]
    so callbacks like Langfuse can read API key fields.

    This is the root cause of: Claude Code requests missing user_api_key_hash in Langfuse.
    """
    import litellm

    test_api_key_hash = "sk-hashed-1234567890abcdef"
    test_team_id = "team-test-123"
    test_key_alias = "my-test-key"

    # Simulate what happens for /v1/messages: metadata is in "litellm_metadata", not "metadata"
    kwargs = {
        "model": "claude-3-5-sonnet",
        "messages": [{"role": "user", "content": "hello"}],
        "litellm_call_id": "test-call-id-123",
        "litellm_metadata": {
            "user_api_key_hash": test_api_key_hash,
            "user_api_key_alias": test_key_alias,
            "user_api_key_team_id": test_team_id,
            "user_api_key_user_id": "user-123",
            "user_api_key": test_api_key_hash,
        },
    }

    logging_obj, returned_kwargs = litellm.utils.function_setup(
        original_function="anthropic_messages",
        rules_obj=litellm.utils.Rules(),
        start_time=time.time(),
        **kwargs,
    )

    # litellm_params["metadata"] must contain the API key fields
    litellm_params = logging_obj.model_call_details.get("litellm_params", {})
    metadata = litellm_params.get("metadata")
    assert metadata is not None, "litellm_params['metadata'] should not be None"
    assert isinstance(metadata, dict), "litellm_params['metadata'] should be a dict"
    assert metadata.get("user_api_key_hash") == test_api_key_hash
    assert metadata.get("user_api_key_alias") == test_key_alias
    assert metadata.get("user_api_key_team_id") == test_team_id

    # litellm_metadata should also be preserved
    litellm_metadata = litellm_params.get("litellm_metadata")
    assert litellm_metadata is not None
    assert litellm_metadata.get("user_api_key_hash") == test_api_key_hash

    # metadata should be a COPY, not an alias — mutating one must not affect the other
    assert metadata is not litellm_metadata, "litellm_params['metadata'] should be a copy, not the same object"


def test_function_setup_litellm_metadata_guardrail_writes_visible_after_setup():
    """
    Regression test for LIT-4512: guardrail writes into the request's
    "litellm_metadata" bucket that happen AFTER function_setup (the proxy
    initializes the logging object before pre-call guardrails run) must be
    visible to the logging object and survive merge_litellm_metadata, so
    /v1/messages spend logs carry guardrail_information and
    applied_guardrails just like /v1/chat/completions.
    """
    import litellm
    from litellm.litellm_core_utils.core_helpers import get_or_create_metadata_bucket
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    kwargs = {
        "model": "claude-3-5-sonnet",
        "messages": [{"role": "user", "content": "hello"}],
        "litellm_call_id": "test-call-id-lit4512",
        "litellm_metadata": {
            "user_api_key_hash": "sk-hashed-lit4512",
            "guardrails": ["pam-ethical-request"],
        },
    }

    logging_obj, returned_kwargs = litellm.utils.function_setup(
        original_function="anthropic_messages",
        rules_obj=litellm.utils.Rules(),
        start_time=time.time(),
        **kwargs,
    )

    guardrail_entry = {
        "guardrail_name": "pam-ethical-request",
        "guardrail_mode": "pre_call",
        "guardrail_status": "success",
    }
    _, metadata_bucket = get_or_create_metadata_bucket(returned_kwargs)
    metadata_bucket["standard_logging_guardrail_information"] = [guardrail_entry]
    metadata_bucket["applied_guardrails"] = ["pam-ethical-request"]

    litellm_params = logging_obj.model_call_details.get("litellm_params", {})
    litellm_metadata = litellm_params.get("litellm_metadata")
    assert litellm_metadata is not None
    assert litellm_metadata.get("standard_logging_guardrail_information") == [guardrail_entry], (
        "guardrail writes after function_setup must be visible to the logging object"
    )
    assert litellm_metadata.get("applied_guardrails") == ["pam-ethical-request"]

    merged = StandardLoggingPayloadSetup.merge_litellm_metadata(litellm_params)
    assert merged.get("standard_logging_guardrail_information") == [guardrail_entry]
    assert merged.get("applied_guardrails") == ["pam-ethical-request"]


def test_get_standard_logging_metadata_merges_recorded_applied_guardrails():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    result = StandardLoggingPayloadSetup.get_standard_logging_metadata(
        metadata={"applied_guardrails": ["blocker"]},
        litellm_params={},
        applied_guardrails=["guard-a", "blocker", "guard-b"],
    )
    assert result["applied_guardrails"] == ["guard-a", "blocker", "guard-b"]

    result = StandardLoggingPayloadSetup.get_standard_logging_metadata(
        metadata={"applied_guardrails": ["blocker"]},
        litellm_params={},
        applied_guardrails=["guard-a"],
    )
    assert result["applied_guardrails"] == ["guard-a", "blocker"]


def test_function_setup_metadata_takes_precedence_over_litellm_metadata():
    """
    Test that when BOTH metadata and litellm_metadata are present (e.g., user sets
    Anthropic API metadata AND proxy adds litellm_metadata), metadata is used as
    litellm_params["metadata"] and litellm_metadata is stored separately.
    """
    import litellm

    kwargs = {
        "model": "claude-3-5-sonnet",
        "messages": [{"role": "user", "content": "hello"}],
        "litellm_call_id": "test-call-id-456",
        "metadata": {
            "user_id": "anthropic-user-id",
        },
        "litellm_metadata": {
            "user_api_key_hash": "sk-hashed-xyz",
            "user_api_key_team_id": "team-xyz",
        },
    }

    logging_obj, _ = litellm.utils.function_setup(
        original_function="anthropic_messages",
        rules_obj=litellm.utils.Rules(),
        start_time=time.time(),
        **kwargs,
    )

    litellm_params = logging_obj.model_call_details.get("litellm_params", {})

    # When both are present, metadata should be the explicit "metadata" dict
    metadata = litellm_params.get("metadata")
    assert metadata is not None
    assert metadata.get("user_id") == "anthropic-user-id"

    # litellm_metadata should be preserved separately for merge_litellm_metadata()
    litellm_metadata = litellm_params.get("litellm_metadata")
    assert litellm_metadata is not None
    assert litellm_metadata.get("user_api_key_hash") == "sk-hashed-xyz"


def test_update_from_kwargs_litellm_params_metadata_does_not_overwrite_proxy_fields():
    """
    Test the exact bug: when update_from_kwargs is called with litellm_params
    containing a 'metadata' key (e.g. Anthropic's native metadata with user_id),
    it must NOT overwrite proxy key-auth fields already merged from litellm_metadata.

    This is the anthropic_messages code path where async_anthropic_messages_handler
    passes anthropic_messages_optional_request_params (which includes metadata)
    as litellm_params to update_from_kwargs.
    """
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj = Logging(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "test"}],
        stream=False,
        call_type="anthropic_messages",
        start_time=time.time(),
        litellm_call_id="test-overwrite-bug",
        function_id="test-function-id",
    )

    kwargs = {
        "litellm_metadata": {
            "user_api_key_hash": "sk-hashed-proxy",
            "user_api_key_alias": "claude-api",
            "user_api_key_team_id": "team-zurich",
        },
    }

    # Simulate what async_anthropic_messages_handler does:
    # passes Anthropic's native metadata in litellm_params
    logging_obj.update_from_kwargs(
        kwargs=kwargs,
        litellm_params={
            "preset_cache_key": None,
            "stream_response": {},
            "metadata": {"user_id": "anthropic-device-id"},  # Anthropic native metadata
        },
    )

    litellm_params = logging_obj.model_call_details.get("litellm_params", {})
    metadata = litellm_params.get("metadata")

    assert metadata is not None
    # Proxy key-auth fields must survive the litellm_params.update()
    assert metadata.get("user_api_key_hash") == "sk-hashed-proxy"
    assert metadata.get("user_api_key_alias") == "claude-api"
    assert metadata.get("user_api_key_team_id") == "team-zurich"
    # Anthropic native metadata must also be present
    assert metadata.get("user_id") == "anthropic-device-id"


def test_function_setup_empty_metadata_falls_back_to_litellm_metadata():
    """
    Test that when metadata is explicitly set to {} (empty dict), litellm_metadata
    is still used to populate litellm_params["metadata"] so API key fields are visible.
    """
    import litellm

    kwargs = {
        "model": "claude-3-5-sonnet",
        "messages": [{"role": "user", "content": "hello"}],
        "litellm_call_id": "test-call-id-789",
        "metadata": {},
        "litellm_metadata": {
            "user_api_key_hash": "sk-hashed-empty-test",
            "user_api_key_team_id": "team-empty-test",
        },
    }

    logging_obj, _ = litellm.utils.function_setup(
        original_function="anthropic_messages",
        rules_obj=litellm.utils.Rules(),
        start_time=time.time(),
        **kwargs,
    )

    litellm_params = logging_obj.model_call_details.get("litellm_params", {})
    metadata = litellm_params.get("metadata")
    assert metadata is not None
    assert metadata.get("user_api_key_hash") == "sk-hashed-empty-test"
    assert metadata.get("user_api_key_team_id") == "team-empty-test"


def test_failure_handler_skips_sync_callbacks_for_pass_through_requests(logging_obj):
    """Ensure sync failure callbacks are skipped for pass-through endpoint requests.

    Regression test for duplicate Datadog/Arize logs on pass-through endpoint failures.
    The async_failure_handler fires async_log_failure_event; the sync failure_handler
    must NOT also fire log_failure_event for pass-through requests.
    """
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.types.utils import CallTypes

    class DummyLogger(CustomLogger):
        pass

    logging_obj.call_type = CallTypes.pass_through.value
    logging_obj.stream = False
    logging_obj.model_call_details["litellm_params"] = {}
    logging_obj.litellm_params = {}

    dummy_logger = DummyLogger()
    dummy_logger.log_failure_event = MagicMock()

    with patch.object(
        logging_obj,
        "get_combined_callback_list",
        return_value=[dummy_logger],
    ):
        logging_obj.failure_handler(
            exception=Exception("test error"),
            traceback_exception="",
        )

    dummy_logger.log_failure_event.assert_not_called()


@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
def test_failure_handler_runs_sync_callbacks_for_non_pass_through_requests(logging_obj, call_type):
    """Ensure sync failure callbacks still fire for normal (non-pass-through) requests."""
    from litellm.integrations.custom_logger import CustomLogger

    class DummyLogger(CustomLogger):
        pass

    logging_obj.call_type = call_type
    logging_obj.stream = False
    logging_obj.model_call_details["litellm_params"] = {}
    logging_obj.litellm_params = {}

    dummy_logger = DummyLogger()
    dummy_logger.log_failure_event = MagicMock()

    with patch.object(
        logging_obj,
        "get_combined_callback_list",
        return_value=[dummy_logger],
    ):
        logging_obj.failure_handler(
            exception=Exception("test error"),
            traceback_exception="",
        )

    dummy_logger.log_failure_event.assert_called_once()


@pytest.mark.asyncio
async def test_async_failure_handler_runs_callbacks_and_restores_correlation_context(logging_obj):
    """await logging_obj.async_failure_handler(...) must dispatch async failure callbacks
    and, once its own body completes, restore trace_id/session_id contextvars via
    _restore_correlation_context() (the fix for the nested-call context leak)."""
    from litellm._logging import session_id_var, trace_id_var
    from litellm.integrations.custom_logger import CustomLogger

    class DummyLogger(CustomLogger):
        pass

    logging_obj.call_type = "acompletion"
    logging_obj.stream = False
    logging_obj.model_call_details["litellm_params"] = {}
    logging_obj.litellm_params = {}

    dummy_logger = DummyLogger()
    dummy_logger.async_log_failure_event = AsyncMock()

    # logging_obj is constructed by the fixture (before this line runs), so it
    # already captured whatever was ambient at that point as its own pre-call
    # value - assert restoration lands back on THAT captured value, not a
    # value set here (which would be too late to affect __init__'s snapshot).
    trace_id_var.set("mutated-during-call")
    session_id_var.set("mutated-during-call")
    try:
        with patch.object(
            logging_obj,
            "get_combined_callback_list",
            return_value=[dummy_logger],
        ):
            await logging_obj.async_failure_handler(
                exception=Exception("test error"),
                traceback_exception="",
            )

        dummy_logger.async_log_failure_event.assert_called_once()
        assert trace_id_var.get() == logging_obj._pre_call_trace_id
        assert session_id_var.get() == logging_obj._pre_call_session_id
        assert trace_id_var.get() != "mutated-during-call"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_merge_hidden_params_from_response_into_metadata_populates_metadata():
    """Streaming completion path should mirror non-stream: metadata.hidden_params from response."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

    logging_obj = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="merge-hp-test",
        function_id="merge-hp-fn",
    )
    logging_obj.model_call_details = {
        "litellm_params": {"metadata": {}},
    }

    class _Resp:
        _hidden_params = {"response_cost": 0.001, "model_id": "mid-test"}

    logging_obj._merge_hidden_params_from_response_into_metadata(_Resp())
    meta = logging_obj.model_call_details["litellm_params"]["metadata"]
    assert meta["hidden_params"]["response_cost"] == 0.001
    assert meta["hidden_params"]["model_id"] == "mid-test"


def test_merge_hidden_params_from_response_into_metadata_backfills_response_cost():
    """Streaming metadata should include the already-calculated response cost."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

    logging_obj = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="merge-hp-cost-test",
        function_id="merge-hp-cost-fn",
    )
    logging_obj.model_call_details = {
        "litellm_params": {"metadata": {}},
        "response_cost": 0.002,
    }

    class _Resp:
        _hidden_params = {"response_cost": None, "model_id": "mid-test"}

    response = _Resp()
    logging_obj._merge_hidden_params_from_response_into_metadata(response)
    meta = logging_obj.model_call_details["litellm_params"]["metadata"]
    assert meta["hidden_params"]["response_cost"] == 0.002
    assert meta["hidden_params"]["model_id"] == "mid-test"
    assert response._hidden_params["response_cost"] is None


def test_standard_logging_hidden_params_backfills_response_cost_without_mutating_response():
    """Streaming standard logging payload should expose the calculated response cost."""
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.utils import Usage

    logging_obj = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="standard-hp-cost-test",
        function_id="standard-hp-cost-fn",
    )
    logging_obj.model_call_details = {
        "litellm_params": {"metadata": {}, "proxy_server_request": {}},
        "litellm_call_id": "standard-hp-cost-test",
        "call_type": "acompletion",
        "stream": True,
        "model": "gpt-4o-mini",
        "custom_llm_provider": "openai",
        "optional_params": {"stream": True},
        "response_cost": 0.002,
    }
    response = ModelResponse(
        id="standard-hp-cost-response",
        model="gpt-4o-mini",
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    response._hidden_params = {"response_cost": None, "model_id": "mid-test"}

    payload = logging_obj._build_standard_logging_payload(response, datetime.now(), datetime.now())

    assert payload is not None
    assert payload["hidden_params"]["response_cost"] == 0.002
    assert response._hidden_params["response_cost"] is None


def test_merge_hidden_params_from_response_into_metadata_preserves_response_cost():
    """Do not overwrite provider-supplied response cost when it already exists."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

    logging_obj = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="merge-hp-preserve-cost-test",
        function_id="merge-hp-preserve-cost-fn",
    )
    logging_obj.model_call_details = {
        "litellm_params": {"metadata": {}},
        "response_cost": 0.002,
    }

    class _Resp:
        _hidden_params = {"response_cost": 0.001, "model_id": "mid-test"}

    logging_obj._merge_hidden_params_from_response_into_metadata(_Resp())
    meta = logging_obj.model_call_details["litellm_params"]["metadata"]
    assert meta["hidden_params"]["response_cost"] == 0.001
    assert meta["hidden_params"]["model_id"] == "mid-test"


def test_merge_hidden_params_from_response_into_metadata_no_op_when_empty():
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

    logging_obj = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="merge-hp-empty",
        function_id="merge-hp-empty-fn",
    )
    logging_obj.model_call_details = {
        "litellm_params": {"metadata": {"existing": True}},
    }

    class _NoHp:
        _hidden_params = {}

    logging_obj._merge_hidden_params_from_response_into_metadata(_NoHp())
    assert "hidden_params" not in logging_obj.model_call_details["litellm_params"]["metadata"]


# ── StandardLoggingPayloadSetup.get_additional_headers ───────────────────────


def test_get_additional_headers_preserves_provider_request_id():
    """llm_provider-x-request-id must survive the get_additional_headers filter."""
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    raw = {
        "x-ratelimit-remaining-requests": "29999",
        "x-ratelimit-remaining-tokens": "149999970",
        "llm_provider-x-request-id": "req_85f49b546c7b4d3180755621f36631a1",
        "llm_provider-openai-organization": "my-org",
        "llm_provider-openai-processing-ms": "649",
    }

    result = StandardLoggingPayloadSetup.get_additional_headers(raw)

    assert result is not None
    # well-known fields parsed as ints
    assert result["x_ratelimit_remaining_requests"] == 29999  # type: ignore
    assert result["x_ratelimit_remaining_tokens"] == 149999970  # type: ignore
    # provider-specific headers must be preserved verbatim
    assert result["llm_provider-x-request-id"] == "req_85f49b546c7b4d3180755621f36631a1"  # type: ignore
    assert result["llm_provider-openai-organization"] == "my-org"  # type: ignore
    assert result["llm_provider-openai-processing-ms"] == "649"  # type: ignore


def test_get_additional_headers_returns_none_for_none_input():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    assert StandardLoggingPayloadSetup.get_additional_headers(None) is None


def test_get_additional_headers_reset_fields_preserved():
    """x-ratelimit-reset-* fields (added to the TypedDict) must be captured."""
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    raw = {
        "x-ratelimit-reset-requests": "1s",
        "x-ratelimit-reset-tokens": "100ms",
    }

    result = StandardLoggingPayloadSetup.get_additional_headers(raw)

    assert result is not None
    assert result["x_ratelimit_reset_requests"] == "1s"  # type: ignore
    assert result["x_ratelimit_reset_tokens"] == "100ms"  # type: ignore


# ── litellm_call_id propagation ───────────────────────────────────────────────


def test_get_standard_logging_object_payload_includes_litellm_call_id(logging_obj):
    """litellm_call_id from kwargs must appear in the returned StandardLoggingPayload."""
    import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    call_id = "test-call-id-abc-123"
    now = datetime.datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={"litellm_call_id": call_id, "model": "gpt-4o", "messages": []},
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["litellm_call_id"] == call_id


@pytest.mark.parametrize("status", ["success", "failure"])
def test_get_standard_logging_object_payload_names_the_running_litellm_version(
    logging_obj: LitellmLogging, status: Literal["success", "failure"]
) -> None:
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    now: Final = dt_object(2026, 1, 1, 12, 0, 0)
    payload: Final = get_standard_logging_object_payload(
        kwargs={"model": "gpt-4o", "messages": []},
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status=status,
    )

    assert payload is not None
    assert payload["litellm_version"] == litellm_version


@pytest.mark.parametrize(
    "hidden_params, passed_cache_hit, expected_cache_hit, expected_cost, expected_unique_id",
    [
        ({"cache_hit": True, "response_cost": 0.0}, None, True, 0.0, True),
        ({"cache_hit": True, "response_cost": 0.002}, None, None, 0.002, True),
        ({"cache_hit": True, "response_cost": 0.0}, False, False, 0.0, True),
        ({"response_cost": 0.0}, None, None, 0.0, False),
        ({}, None, None, None, False),
    ],
)
def test_success_handler_logs_a_response_served_from_the_cache_under_a_unique_id(
    hidden_params: dict[str, object],
    passed_cache_hit: bool | None,
    expected_cache_hit: bool | None,
    expected_cost: float | None,
    expected_unique_id: bool,
):
    """A parent call whose response came back from the response cache (an internal sub-call's hit) reuses the
    id of the row that cached it, so its row needs a unique id, and it is a cache hit only when it cost nothing."""
    from litellm.litellm_core_utils.hidden_params import set_hidden_params

    logging_obj: Final = LitellmLogging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="parent-call-id",
        function_id="parent-fn-id",
    )
    logging_obj.update_environment_variables(
        litellm_params={}, optional_params={}, model="gpt-5.6", custom_llm_provider="openai"
    )
    response: Final = ModelResponse(
        id="chatcmpl-cached-src",
        model="gpt-5.6",
        usage=Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
    )
    set_hidden_params(response, dict(hidden_params))

    logging_obj._success_handler_helper_fn(
        result=response,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
        cache_hit=passed_cache_hit,
    )

    payload: Final = logging_obj.model_call_details["standard_logging_object"]
    assert logging_obj.model_call_details["cache_hit"] is expected_cache_hit
    assert payload["cache_hit"] is expected_cache_hit
    if expected_cost is not None:
        assert payload["response_cost"] == expected_cost
    assert payload["id"].startswith("chatcmpl-cached-src_cache_hit") is expected_unique_id
    assert (payload["id"] == "chatcmpl-cached-src") is not expected_unique_id
    assert payload["saved_cache_cost"] == 0.0 or expected_cache_hit is True


@pytest.mark.parametrize(
    "client_sent_oauth_token, custom_llm_provider, expected",
    [(True, "anthropic", True), (True, "bedrock", False), (False, "anthropic", False), (None, "anthropic", None)],
)
def test_get_standard_logging_object_payload_resolves_used_client_oauth_token_against_the_selected_provider(
    logging_obj, client_sent_oauth_token: bool | None, custom_llm_provider: str, expected: bool | None
):
    """The proxy stamps whether the client presented an Anthropic OAuth bearer before routing, but the
    bearer only reaches an Anthropic deployment, so the logged flag must follow the provider that was called."""
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    request_metadata = {} if client_sent_oauth_token is None else {"used_client_oauth_token": client_sent_oauth_token}
    now = datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={
            "model": "claude-sonnet-5",
            "messages": [],
            "custom_llm_provider": custom_llm_provider,
            "litellm_params": {"metadata": request_metadata},
        },
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["metadata"]["used_client_oauth_token"] is expected


@pytest.mark.parametrize(
    "metadata, litellm_metadata, expected",
    [
        ({"used_client_oauth_token": True}, {"used_client_oauth_token": False}, False),
        ({"used_client_oauth_token": False}, {"used_client_oauth_token": True}, True),
        ({"used_client_oauth_token": True}, {"compression_savings": 1}, True),
    ],
)
def test_get_standard_logging_object_payload_takes_used_client_oauth_token_from_the_proxy_stamped_slot(
    logging_obj, metadata: dict, litellm_metadata: dict, expected: bool
):
    """On routes that carry proxy metadata in `litellm_metadata`, `metadata` is the caller's own body field,
    so a caller writing the flag there must not override what the proxy stamped."""
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    now = datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={
            "model": "claude-sonnet-5",
            "messages": [],
            "custom_llm_provider": "anthropic",
            "litellm_params": {"metadata": metadata, "litellm_metadata": litellm_metadata},
        },
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["metadata"]["used_client_oauth_token"] is expected


@pytest.mark.parametrize(
    ("metadata", "litellm_metadata", "expected"),
    [
        (
            {
                "kubernetes_pod_routing": {
                    "service_host": "vllm-headless.ns.svc.cluster.local",
                    "pod_ip": "10.0.0.1",
                    "pod_count": 3,
                    "selection": "round_robin",
                }
            },
            {},
            {
                "service_host": "vllm-headless.ns.svc.cluster.local",
                "pod_ip": "10.0.0.1",
                "pod_count": 3,
                "selection": "round_robin",
            },
        ),
        (
            {},
            {
                "kubernetes_pod_routing": {
                    "service_host": "vllm-headless.ns.svc.cluster.local",
                    "pod_ip": "10.0.0.2",
                    "pod_count": 3,
                    "selection": "session_affinity",
                }
            },
            {
                "service_host": "vllm-headless.ns.svc.cluster.local",
                "pod_ip": "10.0.0.2",
                "pod_count": 3,
                "selection": "session_affinity",
            },
        ),
        (
            {
                "kubernetes_pod_routing": {
                    "service_host": "vllm-headless.ns.svc.cluster.local",
                    "pod_ip": "10.0.0.1",
                    "pod_count": 3,
                    "selection": "round_robin",
                }
            },
            {
                "kubernetes_pod_routing": {
                    "service_host": "vllm-headless.ns.svc.cluster.local",
                    "pod_ip": "10.0.0.3",
                    "pod_count": 3,
                    "selection": "session_affinity_retry",
                }
            },
            {
                "service_host": "vllm-headless.ns.svc.cluster.local",
                "pod_ip": "10.0.0.3",
                "pod_count": 3,
                "selection": "session_affinity_retry",
            },
        ),
    ],
)
def test_standard_logging_payload_resolves_kubernetes_pod_routing_from_metadata_buckets(
    logging_obj: LitellmLogging,
    metadata: dict[str, object],
    litellm_metadata: dict[str, object],
    expected: dict[str, object],
) -> None:
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    now: Final = datetime(2026, 1, 1)
    payload: Final = get_standard_logging_object_payload(
        kwargs={
            "model": "gpt-4o",
            "messages": [],
            "litellm_params": {"metadata": metadata, "litellm_metadata": litellm_metadata},
        },
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["metadata"][KUBERNETES_POD_ROUTING_KEY] == expected


@pytest.mark.parametrize("response_cost", [float("nan"), float("inf"), float("-inf")])
def test_get_standard_logging_object_payload_logs_a_non_finite_response_cost_as_zero(
    logging_obj: LitellmLogging, response_cost: float
) -> None:
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    now: Final = datetime(2026, 1, 1)
    payload: Final = get_standard_logging_object_payload(
        kwargs={"model": "gpt-4o", "messages": [], "litellm_params": {}, "response_cost": response_cost},
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["response_cost"] == 0


def test_an_overflowing_custom_price_records_a_zero_response_cost(caplog: pytest.LogCaptureFixture) -> None:
    messages: Final = [{"role": "user", "content": "hello world"}]
    start_time: Final = datetime.datetime.now()
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=messages,
        stream=False,
        call_type="completion",
        start_time=start_time,
        litellm_call_id="overflow\nforged log line",
        function_id="overflow",
    )
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        response: Final = litellm.completion(
            model="gpt-4o",
            mock_response="hi there",
            messages=messages,
            input_cost_per_token=1e308,
            output_cost_per_token=1e308,
            litellm_logging_obj=logging_obj,
        )
    logging_obj._process_hidden_params_and_response_cost(
        response, start_time=start_time, end_time=datetime.datetime.now()
    )

    assert response._hidden_params["response_cost"] == 0.0
    payload: Final = logging_obj.model_call_details["standard_logging_object"]
    assert json.loads(json.dumps(payload, allow_nan=False, default=str))["response_cost"] == 0.0
    warnings: Final = [r.getMessage() for r in caplog.records if "non-finite response_cost" in r.getMessage()]
    assert warnings == ["Recording a non-finite response_cost as 0 for litellm_call_id=overflowforged log line"]


def test_get_standard_logging_object_payload_carries_matched_access_groups(logging_obj):
    """Access groups stamped at auth time reach the logging payload, so integrations see what a request billed."""
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    now = datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={
            "model": "gpt-4o",
            "messages": [],
            "litellm_params": {
                "metadata": {"user_api_key_matched_model_access_groups": ["premium-pool", "shared-pool"]},
                "proxy_server_request": {"body": {}},
            },
        },
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["request_model_access_groups"] == ("premium-pool", "shared-pool")


def test_get_standard_logging_object_payload_has_no_access_groups_when_unstamped(
    logging_obj,
):
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    now = datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={"model": "gpt-4o", "messages": []},
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["request_model_access_groups"] == ()


def test_get_standard_logging_object_payload_preserves_absent_end_user_as_none(logging_obj):
    from datetime import datetime
    from typing import Final

    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload
    from litellm.types.utils import StandardLoggingPayload

    now: Final = datetime.now()
    payload: Final[StandardLoggingPayload | None] = get_standard_logging_object_payload(
        kwargs={
            "model": "gpt-4o",
            "messages": [],
            "litellm_params": {
                "metadata": {
                    "user_api_key_alias": "test-key-alias",
                    "user_api_key_user_id": "test-key-user",
                    "user_api_key_end_user_id": None,
                },
                "proxy_server_request": {"body": {}},
            },
        },
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["metadata"]["user_api_key_alias"] == "test-key-alias"
    assert payload["metadata"]["user_api_key_user_id"] == "test-key-user"
    assert payload["metadata"]["user_api_key_end_user_id"] is None
    assert payload["end_user"] is None


# ── Azure Model Router selected-model attribution ────────────────────────────


def _model_router_response(selected_model: str, stamp: bool):
    """A ModelResponse as AzureModelRouterConfig hands it back, with or without the stamp."""
    from litellm.llms.azure_ai.common_utils import (
        AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY,
    )
    from litellm.types.utils import ModelResponse

    response = ModelResponse(model=selected_model)
    response._hidden_params = {AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY: selected_model} if stamp else {}
    return response


def test_standard_logging_payload_uses_stamped_model_router_model(logging_obj):
    """
    The selected model must win off the stamp, not off "model-router" appearing in the
    requested model. An operator whose model group is named anything else was invisible
    to the name check, so their logs and spend rows named the router instead.
    """
    import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    now = datetime.datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={
            "model": "azure_ai/smart-pick",
            "custom_llm_provider": "azure_ai",
            "messages": [],
            "litellm_params": {"metadata": {}},
        },
        init_response_obj=_model_router_response("azure_ai/grok-4-1-fast-reasoning", stamp=True),
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["model"] == "azure_ai/grok-4-1-fast-reasoning"


def test_standard_logging_payload_keeps_requested_model_without_router_stamp(
    logging_obj,
):
    """
    Control for the test above: an ordinary azure_ai deployment is unaffected, so the stamp
    is what redirects attribution rather than the response model winning unconditionally.
    """
    import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    now = datetime.datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={
            "model": "azure_ai/smart-pick",
            "custom_llm_provider": "azure_ai",
            "messages": [],
            "litellm_params": {"metadata": {}},
        },
        init_response_obj=_model_router_response("azure_ai/grok-4-1-fast-reasoning", stamp=False),
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["model"] == "azure_ai/smart-pick"


def _make_dict_logging_obj():
    """Build a Logging instance configured for a non-streaming dict result."""
    obj = LitellmLogging(
        model="claude-haiku-4-5@20251001",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        litellm_call_id="test-call-id",
        start_time=time.time(),
        function_id="test-fn",
    )
    obj.model_call_details = {
        "model": "claude-haiku-4-5@20251001",
        "custom_llm_provider": "vertex_ai",
        "litellm_params": {"metadata": {}},
        "response_cost": None,
    }
    return obj


def test_success_handler_computes_cost_for_dict_response():
    """Non-streaming dict responses run through the cost calculator."""
    logging_obj = _make_dict_logging_obj()
    expected_cost = 0.42
    with (
        patch.object(
            logging_obj,
            "response_cost_calculator",
            return_value=expected_cost,
        ) as mock_calc,
        patch.object(
            logging_obj,
            "_build_standard_logging_payload",
            return_value={"response_cost": expected_cost},
        ),
        patch("litellm.litellm_core_utils.litellm_logging.emit_standard_logging_payload"),
        patch.object(
            logging_obj,
            "_is_recognized_call_type_for_logging",
            return_value=False,
        ),
        patch.object(
            logging_obj,
            "_transform_usage_objects",
            side_effect=lambda result: result,
        ),
    ):
        logging_obj.success_handler(
            result={"id": "msg_1"},
            start_time=time.time(),
            end_time=time.time(),
        )
        mock_calc.assert_called_once()
        assert logging_obj.model_call_details["response_cost"] == expected_cost


def test_success_handler_preserves_precomputed_cost_for_dict_response():
    """Precomputed response_cost on model_call_details must not be overwritten."""
    logging_obj = _make_dict_logging_obj()
    precomputed_cost = 1.23
    logging_obj.model_call_details["response_cost"] = precomputed_cost
    with (
        patch.object(
            logging_obj,
            "response_cost_calculator",
            return_value=9.99,
        ) as mock_calc,
        patch.object(
            logging_obj,
            "_build_standard_logging_payload",
            return_value={"response_cost": precomputed_cost},
        ),
        patch("litellm.litellm_core_utils.litellm_logging.emit_standard_logging_payload"),
        patch.object(
            logging_obj,
            "_is_recognized_call_type_for_logging",
            return_value=False,
        ),
        patch.object(
            logging_obj,
            "_transform_usage_objects",
            side_effect=lambda result: result,
        ),
    ):
        logging_obj.success_handler(
            result={"id": "msg_2"},
            start_time=time.time(),
            end_time=time.time(),
        )
        mock_calc.assert_not_called()
        assert logging_obj.model_call_details["response_cost"] == precomputed_cost


def test_success_handler_unified_helper_runs_for_typed_results():
    """Recognized typed responses still flow through the unified helper."""
    logging_obj = _make_dict_logging_obj()
    expected_cost = 0.10
    typed_result = MagicMock()
    typed_result._hidden_params = {}

    with (
        patch.object(
            logging_obj,
            "response_cost_calculator",
            return_value=expected_cost,
        ) as mock_calc,
        patch.object(
            logging_obj,
            "_build_standard_logging_payload",
            return_value={"response_cost": expected_cost},
        ),
        patch("litellm.litellm_core_utils.litellm_logging.emit_standard_logging_payload"),
        patch.object(
            logging_obj,
            "_is_recognized_call_type_for_logging",
            return_value=True,
        ),
        patch.object(
            logging_obj,
            "_transform_usage_objects",
            side_effect=lambda result: result,
        ),
    ):
        logging_obj.success_handler(
            result=typed_result,
            start_time=time.time(),
            end_time=time.time(),
        )
        mock_calc.assert_called_once()
        assert logging_obj.model_call_details["response_cost"] == expected_cost


class TestFirstApiCallStartTimeSetOnce:
    """first_api_call_start_time pins the FIRST provider handoff so
    preprocessing latency excludes retries/backoff (api_call_start_time is
    overwritten on every attempt). It is set ONLY on the logging object's
    model_call_details. It must never be written into
    litellm_params["metadata"] — that is the caller's request metadata,
    echoed back into provider request bodies, spend logs, and batch
    objects (typed Dict[str, str]); a datetime there breaks them. The
    proxy failure path lifts it off the logging object into request_data
    separately (see proxy/utils.py), not via this dict.
    """

    def _logging_obj(self):
        obj = LitellmLogging(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="set-once-1",
            function_id="f1",
        )
        obj.model_call_details["litellm_params"] = {"metadata": {}}
        return obj

    def test_set_once_survives_retry_and_never_touches_user_metadata(self):
        obj = self._logging_obj()
        user_meta = obj.model_call_details["litellm_params"]["metadata"]

        obj.pre_call(input="hi", api_key="sk-test")
        first = obj.model_call_details["first_api_call_start_time"]
        assert first == obj.model_call_details["api_call_start_time"]
        # Set on the logging object only — user metadata untouched.
        assert user_meta == {}
        assert "first_api_call_start_time" not in obj.model_call_details["litellm_params"]

        time.sleep(0.002)  # ensure a distinct retry timestamp
        obj.pre_call(input="hi", api_key="sk-test")

        # retry advanced api_call_start_time but NOT first_api_call_start_time
        assert obj.model_call_details["api_call_start_time"] > first
        assert obj.model_call_details["first_api_call_start_time"] == first
        assert user_meta == {}


def test_get_error_information_for_logging_payload_ignores_spoofed_disconnect_without_flag():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    baseline = StandardLoggingPayloadSetup.get_error_information(
        original_exception=ValueError("provider failure"),
    )
    error_information, error_str = StandardLoggingPayloadSetup.get_error_information_for_logging_payload(
        metadata={
            "error_information": {
                "error_code": "499",
                "error_message": "Client disconnected the request",
                "error_class": "ClientDisconnected",
            }
        },
        original_exception=ValueError("provider failure"),
        error_str="provider failure",
    )
    assert error_information == baseline
    assert error_str == "provider failure"


def test_get_error_information_for_logging_payload_client_disconnect():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    custom_error = {
        "error_code": "499",
        "error_message": "Client disconnected the request",
        "error_class": "ClientDisconnected",
    }
    error_information, error_str = StandardLoggingPayloadSetup.get_error_information_for_logging_payload(
        metadata={"client_disconnected": True, "error_information": custom_error},
        original_exception=None,
        error_str=None,
    )
    assert error_information == custom_error
    assert error_str == "Client disconnected the request"

    error_information, error_str = StandardLoggingPayloadSetup.get_error_information_for_logging_payload(
        metadata={"client_disconnected": True},
        original_exception=None,
        error_str="existing error",
    )
    assert error_information["error_code"] == "499"
    assert error_str == "existing error"

    baseline = StandardLoggingPayloadSetup.get_error_information(
        original_exception=None,
    )
    error_information, error_str = StandardLoggingPayloadSetup.get_error_information_for_logging_payload(
        metadata={},
        original_exception=None,
        error_str=None,
    )
    assert error_information == baseline
    assert error_str is None


def test_get_error_information_proxy_exception_preserves_message():
    """ProxyException keeps its text in ``.message`` (str() was empty pre-fix),
    so error_information must still surface the message and code."""
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
    from litellm.proxy._types import ProxyException

    msg = "Authentication Error, Invalid proxy server token passed."
    exc = ProxyException(message=msg, type="auth_error", param="key", code=401)

    info = StandardLoggingPayloadSetup.get_error_information(original_exception=exc)
    assert info["error_message"] == msg
    assert info["error_class"] == "ProxyException"
    assert info["error_code"] == "401"


def test_get_error_information_logs_http_status_for_context_window_overflow():
    """The overflow error answers clients with code context_length_exceeded, but logs,
    Usage errors, OTel and Datadog read error_code as the HTTP status."""
    from litellm.exceptions import ContextWindowExceededError
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    overflow = ContextWindowExceededError(
        message="prompt is too long: 1350057 tokens > 1000000 maximum", model="claude", llm_provider="anthropic"
    )

    info = StandardLoggingPayloadSetup.get_error_information(original_exception=overflow)

    assert (overflow.code, info["error_code"]) == ("context_length_exceeded", "400")


def test_get_error_information_keeps_overflow_code_when_the_error_has_no_http_status():
    """A streamed reply that overflows after HTTP 200 raises an error with the overflow
    code and no status, so the code is the only error code there is to log."""
    import httpx
    import openai

    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    mid_stream_overflow = openai.APIError(
        message="This model's maximum context length is 8192 tokens",
        request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        body={"code": "context_length_exceeded"},
    )

    info = StandardLoggingPayloadSetup.get_error_information(original_exception=mid_stream_overflow)

    assert (getattr(mid_stream_overflow, "status_code", None), info["error_code"]) == (None, "context_length_exceeded")


def test_get_error_information_prefers_message_attribute_over_empty_str():
    """error_message must come from a populated ``.message`` even when the
    exception's __str__ is empty — guards classes that store the text on
    ``.message`` without forwarding it to ``Exception.__init__``."""
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    class _SilentExc(Exception):
        def __init__(self):
            self.message = "real failure detail"
            self.code = 401

        def __str__(self):
            return ""

    info = StandardLoggingPayloadSetup.get_error_information(original_exception=_SilentExc())
    assert info["error_message"] == "real failure detail"
    assert info["error_code"] == "401"


def _anthropic_messages_logging_obj():
    return LitellmLogging(
        model="openai/my-local",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=time.time(),
        litellm_call_id="28595",
        function_id="28595",
    )


def _responses_api_response_with_text(text="hello world"):
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse

    return ResponsesAPIResponse(
        id="resp-28595",
        created_at=1700000000,
        output=[
            ResponseOutputMessage(
                id="msg-1",
                type="message",
                role="assistant",
                status="completed",
                content=[ResponseOutputText(annotations=[], text=text, type="output_text")],
            )
        ],
        usage=ResponseAPIUsage(input_tokens=11, output_tokens=7, total_tokens=18),
    )


@pytest.mark.parametrize(
    "event_cls, event_type",
    [
        ("ResponseCompletedEvent", "response.completed"),
        ("ResponseIncompleteEvent", "response.incomplete"),
        ("ResponseFailedEvent", "response.failed"),
    ],
)
def test_handle_anthropic_messages_response_logging_translates_terminal_responses_api_event(event_cls, event_type):
    """Regression for #28595 / #28943. When anthropic_messages routes to the OpenAI
    Responses backend and stream=True, success_handler receives a terminal Responses
    API event. The handler must translate it to a ModelResponse whose choices carry
    the assistant text, so the proxy UI Logs tab (which reads response.choices[0])
    renders the response content instead of "No response data available"."""
    import importlib

    openai_types = importlib.import_module("litellm.types.llms.openai")
    EventClass = getattr(openai_types, event_cls)

    logging_obj = _anthropic_messages_logging_obj()
    inner_response = _responses_api_response_with_text("hello world")
    event = EventClass(type=event_type, response=inner_response)

    result = logging_obj._handle_anthropic_messages_response_logging(result=event)

    assert isinstance(result, ModelResponse)
    assert result.choices[0].message.content == "hello world"  # type: ignore[union-attr]
    assert result.usage.prompt_tokens == 11  # type: ignore[attr-defined]
    assert result.usage.completion_tokens == 7  # type: ignore[attr-defined]


def test_handle_anthropic_messages_response_logging_translates_bare_responses_api_response():
    """Non-streaming bridge path: result is a bare ResponsesAPIResponse (no event wrap)."""
    logging_obj = _anthropic_messages_logging_obj()
    result = logging_obj._handle_anthropic_messages_response_logging(
        result=_responses_api_response_with_text("hi there")
    )

    assert isinstance(result, ModelResponse)
    assert result.choices[0].message.content == "hi there"  # type: ignore[union-attr]
    assert result.usage.total_tokens == 18  # type: ignore[attr-defined]


def test_handle_anthropic_messages_response_logging_keeps_the_served_response_id():
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from litellm.responses.utils import ResponsesAPIRequestUtils
    from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse

    served_id = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="openai", model_id="deployment-1", response_id="resp_upstream"
    )
    logging_obj = _anthropic_messages_logging_obj()
    result = logging_obj._handle_anthropic_messages_response_logging(
        result=ResponsesAPIResponse(
            id=served_id,
            created_at=1700000000,
            output=[
                ResponseOutputMessage(
                    id="msg-1",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[ResponseOutputText(annotations=[], text="hi", type="output_text")],
                )
            ],
            usage=ResponseAPIUsage(input_tokens=2, output_tokens=1, total_tokens=3),
            service_tier="flex",
        )
    )

    assert isinstance(result, ModelResponse)
    assert result.id == served_id, "the spend log row must keep the id the caller was served"
    assert result.service_tier == "flex"


def test_handle_anthropic_messages_response_logging_bills_the_bridged_chat_completion_not_the_served_body():
    """A chat deployment answers /v1/messages through the chat bridge. The Anthropic body served to the
    caller has no reasoning token field, so the spend row must come from the recorded chat completion."""
    from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
    from litellm.types.utils import CompletionTokensDetailsWrapper, Usage

    chat_completion = ModelResponse(
        id="chatcmpl-upstream",
        model="gpt-5.6",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "answer"}, "finish_reason": "stop"}],
        usage=Usage(
            prompt_tokens=1240,
            completion_tokens=4040,
            total_tokens=5280,
            completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=3480),
        ),
    )
    served = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response=chat_completion)
    assert served is not None
    logging_obj = _anthropic_messages_logging_obj()
    logging_obj.record_bridged_model_response(chat_completion)

    logged = logging_obj._handle_anthropic_messages_response_logging(result=dict(served))

    assert isinstance(logged, ModelResponse)
    assert logged.id == served["id"], "the spend log row keeps the id the caller was served"
    assert logged.usage.completion_tokens == 4040  # type: ignore[attr-defined]
    assert logged.usage.completion_tokens_details.reasoning_tokens == 3480  # type: ignore[attr-defined]


def test_handle_anthropic_messages_response_logging_reparses_the_served_body_without_a_bridged_completion():
    logging_obj = _anthropic_messages_logging_obj()
    logging_obj.optional_params = {}

    logged = logging_obj._handle_anthropic_messages_response_logging(
        result={
            "id": "msg_native",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "answer"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 7},
        }
    )

    assert isinstance(logged, ModelResponse)
    assert logged.id == "msg_native"
    assert logged.usage.completion_tokens == 7  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_a_native_messages_reply_that_rescues_a_blocked_bridged_one_logs_its_own_usage() -> None:
    from litellm.utils import _schedule_async_success_logging

    blocked: Final = ModelResponse(
        id="chatcmpl-blocked",
        model="gemini-2.5-flash",
        choices=[{"index": 0, "message": {"role": "assistant", "content": None}, "finish_reason": "content_filter"}],
        usage=Usage(prompt_tokens=9, completion_tokens=0, total_tokens=9),
    )
    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.stream = False
    logging_obj.optional_params = {}
    logging_obj.defer_async_logging = True
    _schedule_async_success_logging(logging_obj, blocked, now, now, False)
    logging_obj.record_bridged_model_response(blocked)

    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)
    logged: Final = logging_obj._handle_anthropic_messages_response_logging(
        result=_upstream_messages_reply({"input_tokens": 12, "output_tokens": 7}, "msg_rescued")
    )

    assert (logged.id, logged.choices[0].finish_reason) == ("msg_rescued", "stop")
    assert (logged.usage.prompt_tokens, logged.usage.completion_tokens) == (12, 7)
    assert [usage.prompt_tokens for usage, _ in logging_obj.failed_attempts_owed_on_success] == [9]


def _messages_call_after_a_discarded_reply(
    *,
    route_cost: float | None,
    content_policy_fallback: bool,
    reported_cost: float | None = None,
    leftover_cost: float | None = None,
    usage: Mapping[str, object] | None = MappingProxyType({"input_tokens": 9, "output_tokens": 0}),
) -> LitellmLogging:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.stream = False
    logging_obj.optional_params = {}
    logging_obj.defer_async_logging = True
    logging_obj.model_call_details["custom_llm_provider"] = "edenai" if reported_cost else "anthropic"
    if route_cost is not None:
        logging_obj.record_route_cost(route_cost)
    if reported_cost is not None:
        logging_obj.record_upstream_charge(reported_cost)
    if leftover_cost is not None:
        logging_obj.model_call_details["response_cost"] = leftover_cost
    reply: Final = {**_upstream_messages_reply(dict(usage or {})), "model": "claude-haiku-5-5"}
    refused: Final = {key: value for key, value in reply.items() if usage is not None or key != "usage"}
    _schedule_async_success_logging(logging_obj, refused, now, now, False)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=content_policy_fallback)
    return logging_obj


def test_a_cost_the_route_already_set_is_billed_once_with_the_discarded_reply_it_rescued() -> None:
    logging_obj: Final = _messages_call_after_a_discarded_reply(route_cost=0.5, content_policy_fallback=True)
    logging_obj.model_call_details["response_cost"] = 0.25
    reply: Final = _upstream_messages_reply({"input_tokens": 12, "output_tokens": 7}, "msg_rescued")

    for _ in range(2):
        logging_obj._success_handler_helper_fn(result=dict(reply))
        payload = logging_obj.model_call_details["standard_logging_object"]
        assert (payload["prompt_tokens"], payload["completion_tokens"]) == (21, 7)
        assert payload["response_cost"] == pytest.approx(0.75)


def test_a_cost_the_route_already_set_stays_as_is_after_an_ordinary_error_fallback() -> None:
    logging_obj: Final = _messages_call_after_a_discarded_reply(route_cost=None, content_policy_fallback=False)
    logging_obj.model_call_details["response_cost"] = 0.25

    logging_obj._success_handler_helper_fn(result=_upstream_messages_reply({"input_tokens": 12, "output_tokens": 7}))

    payload: Final = logging_obj.model_call_details["standard_logging_object"]
    assert (payload["prompt_tokens"], payload["completion_tokens"], payload["response_cost"]) == (12, 7, 0.25)


def test_the_route_price_of_a_discarded_reply_does_not_price_the_answer_that_replaces_it() -> None:
    logging_obj: Final = _messages_call_after_a_discarded_reply(route_cost=0.5, content_policy_fallback=True)
    answer: Final = ModelResponse(model="gemini-2.5-flash", usage=Usage(prompt_tokens=9, total_tokens=9))
    answer._hidden_params = {"custom_llm_provider": "gemini"}

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == [0.5]
    assert logging_obj.response_cost_calculator(result=answer) != 0.5


@pytest.mark.parametrize(("route_cost", "reported_cost"), [(0.5, None), (None, 0.5)])
def test_an_answer_without_a_cost_of_its_own_is_priced_from_its_own_tokens_after_a_discarded_reply(
    route_cost: float | None, reported_cost: float | None
) -> None:
    logging_obj: Final = _messages_call_after_a_discarded_reply(
        route_cost=route_cost, reported_cost=reported_cost, content_policy_fallback=True
    )
    logging_obj.model_call_details["custom_llm_provider"] = "deepseek"
    answer: Final = {**_upstream_messages_reply({"input_tokens": 12, "output_tokens": 7}), "model": "deepseek-chat"}
    price: Final = litellm.get_model_info("deepseek-chat", custom_llm_provider="deepseek")

    logging_obj._success_handler_helper_fn(result=answer)

    payload: Final = logging_obj.model_call_details["standard_logging_object"]
    own_cost: Final = 12 * price["input_cost_per_token"] + 7 * price["output_cost_per_token"]
    assert own_cost > 0
    assert (payload["prompt_tokens"], payload["completion_tokens"]) == (21, 7)
    assert payload["response_cost"] == pytest.approx(0.5 + own_cost)


@pytest.mark.parametrize("usage", [None, {"input_tokens": 30, "output_tokens": 1, "cache_read_input_tokens": "7"}])
def test_the_cost_a_discarded_reply_reported_is_owed_with_its_margin_when_its_usage_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, usage: dict[str, object] | None
) -> None:
    monkeypatch.setattr(litellm, "cost_margin_config", {"edenai": {"percentage": 0.1}})
    logging_obj: Final = _messages_call_after_a_discarded_reply(
        route_cost=None, reported_cost=0.5, usage=usage, content_policy_fallback=True
    )

    owed: Final = [(usage.total_tokens, cost) for usage, cost in logging_obj.failed_attempts_owed_on_success]
    assert owed == [(0, pytest.approx(0.55))]


@pytest.mark.parametrize("margin,discount,spend", [(0.0, 0.0, 0.03), (0.1, 0.0, 0.0315), (0.0, 0.2, 0.027)])
def test_a_refusal_and_an_answer_with_stated_costs_adjust_only_the_refusal(
    monkeypatch: pytest.MonkeyPatch, margin: float, discount: float, spend: float
) -> None:
    monkeypatch.setattr(litellm, "cost_margin_config", {"edenai": {"percentage": margin}})
    monkeypatch.setattr(litellm, "cost_discount_config", {"edenai": discount})
    logging_obj: Final = _messages_call_after_a_discarded_reply(
        route_cost=None, reported_cost=0.015, content_policy_fallback=True
    )
    logging_obj.record_upstream_charge(0.015)
    logging_obj._success_handler_helper_fn(result=_upstream_messages_reply({"input_tokens": 12, "output_tokens": 7}))

    assert logging_obj.model_call_details["standard_logging_object"]["response_cost"] == pytest.approx(spend)


def test_a_reported_cost_of_zero_prices_a_discarded_reply_like_a_direct_one() -> None:
    direct: Final = _anthropic_messages_logging_obj()
    direct.stream = False
    direct.optional_params = {}
    direct.model_call_details["custom_llm_provider"] = "anthropic"
    direct.record_upstream_charge(0.0)
    direct._success_handler_helper_fn(result=ModelResponse(model="claude-haiku-5-5", usage=Usage(prompt_tokens=9)))
    discarded: Final = _messages_call_after_a_discarded_reply(
        route_cost=None, reported_cost=0.0, content_policy_fallback=True
    )

    own_cost: Final = direct.model_call_details["response_cost"]
    assert own_cost > 0
    assert [cost for _, cost in discarded.failed_attempts_owed_on_success] == [pytest.approx(own_cost)]


def test_a_cost_left_by_another_round_does_not_price_the_discarded_reply() -> None:
    logging_obj: Final = _messages_call_after_a_discarded_reply(
        route_cost=None, leftover_cost=0.5, content_policy_fallback=True
    )
    price: Final = litellm.get_model_info("claude-haiku-5-5", custom_llm_provider="anthropic")

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == [
        pytest.approx(9 * price["input_cost_per_token"])
    ]


def test_the_cost_one_reply_reported_is_not_charged_for_the_next_discarded_reply() -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    logging_obj: Final = _messages_call_after_a_discarded_reply(
        route_cost=None, reported_cost=0.5, content_policy_fallback=False
    )
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    refused: Final = ModelResponse(model="claude-haiku-5-5", usage=Usage(prompt_tokens=20, total_tokens=20))
    _schedule_async_success_logging(logging_obj, refused, now, now, False)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)
    price: Final = litellm.get_model_info("claude-haiku-5-5", custom_llm_provider="anthropic")

    assert logging_obj.failed_attempts_owed_on_success[-1][1] == pytest.approx(20 * price["input_cost_per_token"])


@pytest.mark.parametrize("stated_by_provider", [False, True])
def test_every_round_of_a_refused_tool_loop_is_billed_at_its_own_cost(stated_by_provider: bool) -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.stream = False
    logging_obj.optional_params = {}
    logging_obj.defer_async_logging = True
    logging_obj.model_call_details["custom_llm_provider"] = "edenai" if stated_by_provider else "anthropic"
    for tokens, cost in ((10, 0.1), (20, 0.2), (40, 0.4)):
        reply = _upstream_messages_reply({"input_tokens": tokens, "output_tokens": 1})
        (logging_obj.record_upstream_charge if stated_by_provider else logging_obj.record_route_cost)(cost)
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)
    logging_obj.model_call_details["custom_llm_provider"] = "deepseek"
    answer: Final = {**_upstream_messages_reply({"input_tokens": 12, "output_tokens": 7}), "model": "deepseek-chat"}
    price: Final = litellm.get_model_info("deepseek-chat", custom_llm_provider="deepseek")

    logging_obj._success_handler_helper_fn(result=answer)

    payload: Final = logging_obj.model_call_details["standard_logging_object"]
    own_cost: Final = 12 * price["input_cost_per_token"] + 7 * price["output_cost_per_token"]
    assert (payload["prompt_tokens"], payload["completion_tokens"]) == (82, 10)
    assert payload["response_cost"] == pytest.approx(0.7 + own_cost)


def test_a_refused_tool_loop_bills_no_cached_round_and_survives_unreadable_usage() -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.stream = False
    logging_obj.optional_params = {}
    logging_obj.defer_async_logging = True
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    for usage, cache_hit in (
        ({"input_tokens": 10, "output_tokens": 1}, True),
        ({"input_tokens": 20, "output_tokens": 1}, False),
        ({"input_tokens": None, "output_tokens": None}, False),
        ({"input_tokens": 30, "output_tokens": 1, "cache_read_input_tokens": "7"}, False),
    ):
        reply = {**_upstream_messages_reply(usage), "model": "claude-haiku-5-5"}
        logging_obj.model_call_details["cache_hit"] = cache_hit
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    cached, live = logging_obj.failed_attempts_owed_on_success
    price: Final = litellm.get_model_info("claude-haiku-5-5", custom_llm_provider="anthropic")
    assert cached[1] == 0
    assert live[1] == pytest.approx(20 * price["input_cost_per_token"] + price["output_cost_per_token"])


@pytest.mark.parametrize("priced_by", ["usage", "route", "bridge"])
def test_a_refused_tool_loop_pays_the_fixed_margin_once(monkeypatch: pytest.MonkeyPatch, priced_by: str) -> None:
    from litellm.utils import _schedule_async_success_logging

    fee: Final = 0.5
    monkeypatch.setattr(litellm, "cost_margin_config", {"anthropic": {"fixed_amount": fee}})
    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.stream = False
    logging_obj.optional_params = {}
    logging_obj.defer_async_logging = True
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    price: Final = litellm.get_model_info("claude-haiku-5-5", custom_llm_provider="anthropic")
    token_costs: Final = tuple(
        tokens * price["input_cost_per_token"] + price["output_cost_per_token"] for tokens in (10, 20, 40)
    )
    for tokens, token_cost, cache_hit in zip((10, 20, 40), token_costs, (True, False, False)):
        reply = {
            **_upstream_messages_reply({"input_tokens": tokens, "output_tokens": 1}),
            "model": "claude-haiku-5-5",
        }
        logging_obj.model_call_details["cache_hit"] = cache_hit
        if priced_by != "usage":
            logging_obj.cost_breakdown = {"margin_fixed_amount": fee, "total_cost": token_cost + fee}
        if priced_by == "route":
            logging_obj.record_route_cost(token_cost + fee)
        if priced_by == "bridge":
            bridged = ModelResponse(model="claude-haiku-5-5", usage=Usage(prompt_tokens=tokens, completion_tokens=1))
            bridged._hidden_params["response_cost"] = token_cost + fee
            logging_obj.record_bridged_model_response(bridged)
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx(
        [0, token_costs[1] + fee, token_costs[2]]
    )


@pytest.mark.parametrize("tool_rounds", [1, 2])
def test_a_tool_loop_ending_in_a_refusal_anthropic_does_not_bill_raises_no_zero_cost_warning(tool_rounds: int) -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.model = "claude-haiku-5-5"
    logging_obj.stream = False
    logging_obj.optional_params = {}
    logging_obj.defer_async_logging = True
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    reply: Final = {
        **_upstream_messages_reply({"input_tokens": 100, "output_tokens": 5}),
        "model": "claude-haiku-5-5",
    }
    refusal: Final = {
        **reply,
        "content": [],
        "stop_reason": "refusal",
        "usage": {"input_tokens": 500, "output_tokens": 0},
    }
    for served in (*(reply for _ in range(tool_rounds)), refusal):
        _schedule_async_success_logging(logging_obj, served, now, now, False)
        logging_obj.record_tool_loop_reply(served)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    costs: Final = [cost for _, cost in logging_obj.failed_attempts_owed_on_success]
    assert all(cost > 0 for cost in costs[:-1])
    assert (len(costs), costs[-1]) == (tool_rounds + 1, 0)
    assert not logging_obj.zero_cost_warned


@pytest.mark.parametrize(
    "margin,factor,fee", [({"fixed_amount": 0.5}, 1.0, 0.5), ({"percentage": 0.1}, 1.1, 0.0), ({}, 1.0, 0.0)]
)
def test_a_refused_tool_loop_with_stated_costs_pays_the_fixed_margin_once(
    monkeypatch: pytest.MonkeyPatch, margin: dict[str, float], factor: float, fee: float
) -> None:
    from litellm.utils import _schedule_async_success_logging

    monkeypatch.setattr(litellm, "cost_margin_config", {"edenai": margin} if margin else {})
    unpriced: Final = {"mode": "chat", "litellm_provider": "edenai"}
    monkeypatch.setitem(litellm.model_cost, "edenai/anthropic/claude-haiku-5-5", unpriced)
    now: Final = datetime.datetime.now()
    reply: Final = _upstream_messages_reply({"input_tokens": 11, "output_tokens": 2})
    logging_obj: Final = _logging_obj_answered_by(reply, False, "edenai")
    logging_obj.model = "anthropic/claude-haiku-5-5"
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    for charge in (0.02, 0.04, 0.03):
        logging_obj.record_upstream_charge(charge)
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx(
        [0.02 * factor + fee, 0.04 * factor, 0.03 * factor]
    )


def test_a_refused_tool_loop_prices_each_reply_a_provider_without_a_stated_cost_sent() -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    replies: Final = tuple(
        {**_upstream_messages_reply({"input_tokens": tokens, "output_tokens": 1}), "model": "claude-haiku-4-5"}
        for tokens in (10, 200, 3000)
    )
    logging_obj: Final = _logging_obj_answered_by(replies[0], False, "opencode")
    logging_obj.model = "claude-haiku-4-5"
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    for reply in replies:
        logging_obj.model_call_details["httpx_response"] = httpx.Response(
            200, json=reply, request=httpx.Request("POST", "https://upstream.test/v1/messages")
        )
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    price: Final = litellm.get_model_info("claude-haiku-4-5", custom_llm_provider="opencode")
    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx(
        [tokens * price["input_cost_per_token"] + price["output_cost_per_token"] for tokens in (10, 200, 3000)]
    )


@pytest.mark.parametrize("cached_after_each", [False, True])
def test_a_tool_loop_holds_only_the_last_request_it_sent(cached_after_each: bool) -> None:
    logging_obj: Final = _anthropic_messages_logging_obj()
    reply: Final = _upstream_messages_reply({"input_tokens": 10, "output_tokens": 1})
    sent: Final[list[weakref.ref[httpx.Request]]] = []
    for _ in range(4):
        request = httpx.Request("POST", "https://upstream.test/v1/messages", content=b"prompt")
        sent.append(weakref.ref(request))
        logging_obj.model_call_details["httpx_response"] = httpx.Response(200, json=reply, request=request)
        del request
        logging_obj.record_tool_loop_reply(reply)
        if cached_after_each:
            logging_obj.record_tool_loop_reply(reply)
    gc.collect()

    assert [request() is not None for request in sent] == [False, False, False, True]


def test_pricing_a_refused_tool_loop_leaves_the_last_response_with_its_request_and_headers_on_the_call() -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.stream = False
    logging_obj.optional_params = {}
    logging_obj.defer_async_logging = True
    priced: Final = _upstream_messages_reply({"input_tokens": 10, "output_tokens": 1})
    without_usage: Final = {key: value for key, value in priced.items() if key != "usage"}
    for number, reply in enumerate((priced, priced, without_usage)):
        logging_obj.model_call_details["httpx_response"] = httpx.Response(
            200, json=reply, request=httpx.Request("POST", "https://upstream.test/v1/messages", json={"turn": number})
        )
        logging_obj.model_call_details["response_headers"] = {"turn": str(number)}
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert json.loads(logging_obj.model_call_details["httpx_response"].request.content) == {"turn": 2}
    assert logging_obj.model_call_details["response_headers"] == {"turn": "2"}


@pytest.mark.parametrize("last_round_tokens,reason", [(0, "missing_pricing_key"), (5, None)])
def test_a_refused_tool_loop_reports_the_missing_price_of_its_rounds_only_when_it_cost_nothing(
    monkeypatch: pytest.MonkeyPatch, last_round_tokens: int, reason: str | None
) -> None:
    from litellm.utils import _schedule_async_success_logging

    rates: Final = {"output_cost_per_token": 0.001}
    monkeypatch.setitem(litellm.model_cost, "priced-deployment", {**rates, "litellm_provider": "anthropic"})
    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.update_from_kwargs(
        kwargs={},
        optional_params={},
        litellm_params={**rates, "metadata": {"model_info": {"id": "priced-deployment", **rates}}},
    )
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    refusal: Final = {
        **_upstream_messages_reply({"input_tokens": 100, "output_tokens": 0}),
        "content": [],
        "stop_reason": "refusal",
    }
    for reply in (
        _upstream_messages_reply({"input_tokens": 100, "output_tokens": 0}),
        _upstream_messages_reply({"input_tokens": 100, "output_tokens": last_round_tokens}),
        refusal,
    ):
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    diagnostic: Final = logging_obj.model_call_details["zero_cost_diagnostic"]
    assert (diagnostic and diagnostic["reason"]) == reason


def test_a_refused_tool_loop_keeps_the_token_details_of_each_bridged_reply() -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.stream = False
    logging_obj.optional_params = {}
    logging_obj.defer_async_logging = True
    logging_obj.model_call_details["custom_llm_provider"] = "gemini"
    for reasoning, audio, cache_hit in ((20, 5, False), (30, 7, False), (0, 0, True)):
        if not cache_hit:
            logging_obj.record_bridged_model_response(
                ModelResponse(
                    model="gemini-2.5-flash",
                    usage=Usage(
                        prompt_tokens=10,
                        completion_tokens=40,
                        prompt_tokens_details={"audio_tokens": audio},
                        completion_tokens_details={"reasoning_tokens": reasoning},
                    ),
                )
            )
        logging_obj.model_call_details["cache_hit"] = cache_hit
        served = _upstream_messages_reply({"input_tokens": 10, "output_tokens": 40})
        _schedule_async_success_logging(logging_obj, served, now, now, False)
        logging_obj.record_tool_loop_reply(served)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    owed: Final = tuple(usage for usage, _ in logging_obj.failed_attempts_owed_on_success)
    assert [(usage.prompt_tokens, usage.completion_tokens) for usage in owed] == [(10, 40)] * 3
    assert [usage.completion_tokens_details.reasoning_tokens for usage in owed[:2]] == [20, 30]
    assert owed[2].completion_tokens_details is None
    assert [usage.prompt_tokens_details.audio_tokens for usage in owed[:2]] == [5, 7]


@pytest.mark.asyncio
@pytest.mark.parametrize("counts_cached_tokens", [True, False])
@pytest.mark.parametrize("tool_rounds", [0, 1, 2])
async def test_refused_tool_rounds_stay_on_the_row_but_out_of_the_answering_deployments_token_limits(
    monkeypatch: pytest.MonkeyPatch, tool_rounds: int, counts_cached_tokens: bool
) -> None:
    from litellm.redis.stores.connection import connect
    from litellm.redis.stores.router_usage import RouterUsageStore, UsageCounter
    from litellm.router_strategy import lowest_tpm_rpm_v2
    from litellm.router_utils.pre_call_checks.model_rate_limit_check import ModelRateLimitingCheck
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(lowest_tpm_rpm_v2, "get_utc_datetime", lambda: now)
    deployment: Final = "anthropic/claude-haiku-5-5"
    refusing, answering = (
        {
            "metadata": {
                "model_group": served_by,
                "deployment": deployment,
                "model_info": {"id": served_by, "tpm_counts_cached_tokens": counts_cached_tokens},
            }
        }
        for served_by in ("refusing", "answering")
    )
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.update_from_kwargs(kwargs={}, optional_params={}, litellm_params=refusing)
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    refused: Final = _upstream_messages_reply({"input_tokens": 100, "output_tokens": 5, "cache_read_input_tokens": 40})
    for _ in range(tool_rounds + 1):
        _schedule_async_success_logging(logging_obj, refused, now, now, False)
        logging_obj.record_tool_loop_reply(refused)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)
    logging_obj.update_from_kwargs(kwargs={}, optional_params={}, litellm_params=answering)
    logging_obj._success_handler_helper_fn(result=_upstream_messages_reply({"input_tokens": 12, "output_tokens": 7}))

    fields: Final = logging_obj.model_call_details
    payload: Final = fields["standard_logging_object"]
    payload["hidden_params"]["litellm_model_name"] = deployment
    assert payload["total_tokens"] == 145 * (tool_rounds + 1) + 19
    routing, limits = (RouterUsageStore(connect(None).router_usage()) for _ in range(2))
    await lowest_tpm_rpm_v2.LowestTPMLoggingHandler_v2(usage=routing).async_log_success_event(fields, {}, now, now)
    await ModelRateLimitingCheck(usage=limits, clock=lambda: now).async_log_success_event(fields, {}, now, now)
    minute: Final = UsageCounter.for_deployment("answering", deployment, "tpm", "12-00")
    assert (routing.get_local(minute), limits.get_local(minute)) == (19, 19)


@pytest.mark.parametrize("bridged", [False, True])
def test_a_refused_tool_loop_priced_per_second_pays_for_the_model_time_and_not_for_the_tools(
    monkeypatch: pytest.MonkeyPatch, bridged: bool
) -> None:
    from litellm.utils import _schedule_async_success_logging

    rates: Final = {"input_cost_per_second": 0.01, "output_cost_per_second": 0.0}
    monkeypatch.setitem(litellm.model_cost, "priced-deployment", {**rates, "litellm_provider": "anthropic"})
    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.start_time = now
    logging_obj.update_from_kwargs(
        kwargs={},
        optional_params={},
        litellm_params={"metadata": {"model_info": {"id": "priced-deployment", **rates}}},
    )
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    refused: Final = _upstream_messages_reply({"input_tokens": 100, "output_tokens": 5})
    for model_seconds, elapsed_seconds, cached in (
        (1.0, 1.0, False),
        (2.0, 8.0, False),
        (2.0, 9.0, True),
        (0.5, 14.5, False),
    ):
        logging_obj.model_call_details["cache_hit"] = cached
        logging_obj.set_response_timing_metrics({"_response_ms": elapsed_seconds * 1000.0})
        logging_obj.model_call_details["llm_api_duration_ms"] = model_seconds * 1000.0
        if bridged:
            logging_obj.bridged_model_response = ModelResponse(
                usage=Usage(prompt_tokens=100, completion_tokens=5, total_tokens=105),
                _response_ms=elapsed_seconds * 1000.0,
            )
            logging_obj.bridged_model_response._hidden_params = {"response_cost": elapsed_seconds * 0.01}
        _schedule_async_success_logging(logging_obj, refused, now, now, False)
        logging_obj.record_tool_loop_reply(refused)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx([0.01, 0.02, 0.0, 0.005])
    assert not logging_obj.zero_cost_warned


@pytest.mark.parametrize(
    "first_reply,first_reply_cost",
    [
        ("cached", 0.0),
        ("priced by the route", 0.5),
        ("cost in its usage", 0.5),
        ("cost beside cache counts", 0.5),
        ("list cost", 0.5),
    ],
)
def test_a_refused_tool_loop_priced_per_second_pays_for_the_model_time_after_a_reply_it_does_not_time(
    monkeypatch: pytest.MonkeyPatch, first_reply: str, first_reply_cost: float
) -> None:
    from litellm.utils import _schedule_async_success_logging

    rates: Final = {"input_cost_per_second": 0.01, "output_cost_per_second": 0.0}
    provider: Final = "opencode" if first_reply == "list cost" else "anthropic"
    monkeypatch.setitem(litellm.model_cost, "priced-deployment", {**rates, "litellm_provider": provider})
    now: Final = datetime.datetime.now()
    refused: Final = _upstream_messages_reply({"input_tokens": 100, "output_tokens": 5})
    logging_obj: Final = _logging_obj_answered_by(refused, False, provider)
    logging_obj.update_from_kwargs(
        kwargs={},
        optional_params={},
        litellm_params={**rates, "metadata": {"model_info": {"id": "priced-deployment", **rates}}},
    )
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    logging_obj.model_call_details["llm_api_duration_ms"] = 2000.0
    logging_obj.model_call_details["cache_hit"] = first_reply == "cached"
    if first_reply == "priced by the route":
        logging_obj.record_route_cost(first_reply_cost)
    stated: Final = {
        "cost in its usage": {"cost": first_reply_cost},
        "cost beside cache counts": {
            "cost": first_reply_cost,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
        "list cost": {"opencode": {"list_cost": first_reply_cost}},
    }.get(first_reply, {})
    first: Final = _upstream_messages_reply({"input_tokens": 100, "output_tokens": 5, **stated})
    _set_upstream_reply(logging_obj, first)
    _schedule_async_success_logging(logging_obj, first, now, now, False)
    logging_obj.record_tool_loop_reply(first)
    logging_obj.model_call_details["cache_hit"] = False
    logging_obj._route_priced_cost = None
    for _ in range(2):
        _set_upstream_reply(logging_obj, refused)
        logging_obj.record_tool_loop_reply(refused)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx(
        [first_reply_cost, 0.02, 0.02]
    )


def _set_upstream_reply(logging_obj: LitellmLogging, reply: Mapping[str, object]) -> None:
    logging_obj.model_call_details["httpx_response"] = httpx.Response(
        200, json=dict(reply), request=httpx.Request("POST", "https://upstream.test/v1/messages")
    )


@pytest.mark.parametrize(
    "replies_through_the_gateway_tools,billed", [(0, [0.0001]), (1, [0.02]), (2, [0.02] * 2), (3, [0.02] * 3)]
)
def test_a_cost_stated_in_usage_beats_the_route_price_only_for_a_reply_served_through_gateway_tools(
    replies_through_the_gateway_tools: int, billed: list[float]
) -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    reply: Final = _upstream_messages_reply({"input_tokens": 9, "output_tokens": 1, "cost": 0.02})
    logging_obj: Final = _logging_obj_answered_by(reply, False, "anthropic")
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    logging_obj.record_route_cost(0.0001)
    _schedule_async_success_logging(logging_obj, reply, now, now, False)
    for _ in range(replies_through_the_gateway_tools):
        logging_obj.record_route_cost(0.0001)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == billed


def test_a_reply_that_states_its_cost_does_not_make_the_tool_time_of_later_per_second_replies_billable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.utils import _schedule_async_success_logging

    rates: Final = {"input_cost_per_second": 0.01, "output_cost_per_second": 0.0}
    monkeypatch.setitem(litellm.model_cost, "priced-deployment", {**rates, "litellm_provider": "openai"})
    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.update_from_kwargs(
        kwargs={},
        optional_params={},
        litellm_params={**rates, "metadata": {"model_info": {"id": "priced-deployment", **rates}}},
    )
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    logging_obj.model_call_details["llm_api_duration_ms"] = 2000.0
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    reply: Final = _upstream_messages_reply({"input_tokens": 100, "output_tokens": 5})
    cost_with_tool_time: Final = 0.4
    for stated, stamped in (({"cost": 0.5}, {}), ({}, {"response_cost": cost_with_tool_time})):
        bridged = ModelResponse(
            model="priced-deployment", usage=Usage(prompt_tokens=100, completion_tokens=5, total_tokens=105, **stated)
        )
        bridged._hidden_params = {"custom_llm_provider": "openai", **stamped}
        logging_obj.record_bridged_model_response(bridged)
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx([0.5, 0.02])


@pytest.mark.parametrize("headers_on", ["reply", "call"])
@pytest.mark.parametrize("spilled", [*itertools.product((False, True), repeat=2), (False, True, False)])
def test_each_reply_of_a_refused_tool_loop_is_free_only_when_reserved_capacity_served_it(
    monkeypatch: pytest.MonkeyPatch, headers_on: str, spilled: tuple[bool, ...]
) -> None:
    from litellm.utils import _schedule_async_success_logging

    monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "True")
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/spilled-model",
        {"input_cost_per_token": 0.001, "output_cost_per_token": 0.0, "litellm_provider": "azure", "mode": "chat"},
    )
    now: Final = datetime.datetime.now()
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.model = "spilled-model"
    reservation: Final = {
        "team_id": "team-1",
        "ptu_count": 1,
        "cost_per_ptu_per_hour": 1.0,
        "ptu_effective_from": "2026-01-01",
    }
    logging_obj.update_from_kwargs(
        kwargs={},
        optional_params={},
        litellm_params={"metadata": {"model_info": {"id": "ptu-deployment", **reservation}}},
    )
    logging_obj.model_call_details["custom_llm_provider"] = "azure"
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    reply: Final = _upstream_messages_reply({"input_tokens": 10, "output_tokens": 0})
    for spills in spilled:
        header = {"x-ms-is-spilled-over": "true"} if spills else {}
        bridged = ModelResponse(
            model="spilled-model", usage=Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10)
        )
        bridged._hidden_params = {
            "custom_llm_provider": "azure",
            "additional_headers": {f"llm_provider-{name}": value for name, value in header.items()}
            if headers_on == "reply"
            else {},
        }
        if headers_on == "call":
            logging_obj.model_call_details["response_headers"] = header
        logging_obj.record_bridged_model_response(bridged)
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx(
        [0.01 if spills else 0.0 for spills in spilled]
    )


@pytest.mark.parametrize("tool_rounds", [0, 2])
@pytest.mark.parametrize("own_price", [0.0, 0.001])
@pytest.mark.parametrize(
    "margin,discount,factor,fee",
    [
        ({}, {}, 1.0, 0.0),
        ({"percentage": 0.1}, {}, 1.1, 0.0),
        ({"fixed_amount": 0.5}, {}, 1.0, 0.5),
        ({}, {"edenai": 0.2}, 0.8, 0.0),
        ({}, {"edenai": 1.0}, 0.0, 0.0),
    ],
)
@pytest.mark.parametrize("own_price_wins", [False, True])
def test_a_discarded_reply_pays_the_stated_cost_unless_the_deployments_own_price_is_set_to_win(
    monkeypatch: pytest.MonkeyPatch,
    margin: dict[str, float],
    discount: dict[str, float],
    factor: float,
    fee: float,
    own_price_wins: bool,
    own_price: float,
    tool_rounds: int,
) -> None:
    from litellm.utils import _schedule_async_success_logging

    monkeypatch.setattr(litellm, "cost_margin_config", {"edenai": margin} if margin else {})
    monkeypatch.setattr(litellm, "cost_discount_config", discount)
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", own_price_wins)
    rates: Final = {"input_cost_per_token": own_price, "output_cost_per_token": 2 * own_price}
    monkeypatch.setitem(litellm.model_cost, "priced-deployment", {**rates, "litellm_provider": "edenai"})
    now: Final = datetime.datetime.now()
    refused: Final = {**_upstream_messages_reply({"input_tokens": 11, "output_tokens": 2}), "cost": 0.03}
    logging_obj: Final = _logging_obj_answered_by(refused, False, "edenai")
    logging_obj.update_from_kwargs(
        kwargs={},
        optional_params={},
        litellm_params={**rates, "metadata": {"model_info": {"id": "priced-deployment", **rates}}},
    )
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    for _ in range(tool_rounds + 1):
        logging_obj.record_upstream_charge(0.03)
        _schedule_async_success_logging(logging_obj, refused, now, now, False)
        if tool_rounds:
            logging_obj.record_tool_loop_reply(refused)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert sum(cost for _, cost in logging_obj.failed_attempts_owed_on_success) == pytest.approx(
        (15 * own_price if own_price_wins else 0.03) * factor * (tool_rounds + 1) + fee
    )


@pytest.mark.parametrize("own_price_wins", [False, True])
@pytest.mark.parametrize(
    "base_model,price,discount,request_prices",
    [
        ("listed-model", 0.0, 0.0, {}),
        ("listed-model", 0.001, 1.0, {}),
        ("listed-model", 0.001, 0.2, {}),
        ("anthropic/listed-model", 0.0, 0.0, {}),
        ("unlisted-model", 0.001, 0.0, {}),
        (None, 0.001, 0.0, {}),
        (None, 0.001, 0.0, {"input_cost_per_token": 0.0005, "output_cost_per_token": 0.0007}),
    ],
)
def test_a_discarded_reply_pays_the_stated_cost_whatever_its_base_model_lists(
    monkeypatch: pytest.MonkeyPatch,
    base_model: str | None,
    price: float,
    discount: float,
    request_prices: dict[str, float],
    own_price_wins: bool,
) -> None:
    from litellm.utils import _schedule_async_success_logging

    monkeypatch.setattr(litellm, "cost_discount_config", {"edenai": discount})
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", own_price_wins)
    rates: Final = {"input_cost_per_token": price, "output_cost_per_token": price}
    monkeypatch.setitem(litellm.model_cost, "listed-model", {**rates, "litellm_provider": "edenai", "mode": "chat"})
    monkeypatch.setitem(litellm.model_cost, "based-deployment", {})
    earlier_rates: Final = {"input_cost_per_token": 0.5, "output_cost_per_token": 0.5}
    monkeypatch.setitem(litellm.model_cost, "earlier-deployment", {**earlier_rates, "litellm_provider": "edenai"})
    model_info: Final = {"id": "based-deployment", "base_model": base_model}
    litellm.Router(
        model_list=[
            {
                "model_name": "refusing",
                "litellm_params": {"model": "edenai/unpriced-model", "api_key": "unused"},
                "model_info": model_info,
            }
        ]
    )
    now: Final = datetime.datetime.now()
    refused: Final = _upstream_messages_reply({"input_tokens": 11, "output_tokens": 2})
    logging_obj: Final = _logging_obj_answered_by(refused, False, "edenai")
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    if base_model is None:
        monkeypatch.delitem(litellm.model_cost, "based-deployment")
    earlier: Final = {**earlier_rates, "metadata": {"model_info": {"id": "earlier-deployment"}}}
    for litellm_params in (earlier, {**request_prices, "metadata": {"model_info": model_info}}):
        logging_obj.update_from_kwargs(kwargs={}, optional_params={}, litellm_params=litellm_params)
        logging_obj.response_cost_calculator(result=refused)
        logging_obj.record_upstream_charge(0.03)
        _schedule_async_success_logging(logging_obj, refused, now, now, False)
        logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx(
        [(6.5 if own_price_wins else 0.03) * (1 - discount), 0.03 * (1 - discount)]
    )


@pytest.mark.parametrize("own_price", [None, 0.0])
@pytest.mark.parametrize("pricing_provider", ["opencode", "opencode_go", "empiriolabs", "xai", "perplexity"])
def test_a_discarded_reply_pays_the_stated_cost_whatever_provider_its_rates_come_from(
    monkeypatch: pytest.MonkeyPatch, pricing_provider: str, own_price: float | None
) -> None:
    from litellm.utils import _schedule_async_success_logging

    rates: Final = {} if own_price is None else dict.fromkeys(("input_cost_per_token", "output_cost_per_token"), 0.0)
    monkeypatch.setitem(litellm.model_cost, "borrowing-deployment", {**rates, "litellm_provider": "edenai"})
    now: Final = datetime.datetime.now()
    refused: Final = {**_upstream_messages_reply({"input_tokens": 11, "output_tokens": 2}), "cost": 0.03}
    logging_obj: Final = _logging_obj_answered_by(refused, False, "edenai")
    model_info: Final = {"id": "borrowing-deployment", "pricing_provider": pricing_provider, **rates}
    logging_obj.update_from_kwargs(
        kwargs={}, optional_params={}, litellm_params={**rates, "metadata": {"model_info": model_info}}
    )
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    logging_obj.record_upstream_charge(0.03)
    _schedule_async_success_logging(logging_obj, refused, now, now, False)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx([0.03])


@pytest.mark.parametrize("stated_cost", [float("nan"), float("inf"), -1.0])
def test_a_discarded_reply_is_priced_from_its_usage_when_the_stated_cost_is_not_a_charge(
    monkeypatch: pytest.MonkeyPatch, stated_cost: float
) -> None:
    from litellm.utils import _schedule_async_success_logging

    rates: Final = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}
    monkeypatch.setitem(litellm.model_cost, "priced-deployment", {**rates, "litellm_provider": "edenai"})
    now: Final = datetime.datetime.now()
    refused: Final = _upstream_messages_reply({"input_tokens": 11, "output_tokens": 2})
    logging_obj: Final = _logging_obj_answered_by(refused, False, "edenai")
    logging_obj.update_from_kwargs(
        kwargs={},
        optional_params={},
        litellm_params={**rates, "metadata": {"model_info": {"id": "priced-deployment", **rates}}},
    )
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    logging_obj.record_upstream_charge(stated_cost)
    _schedule_async_success_logging(logging_obj, refused, now, now, False)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx([0.015])


@pytest.mark.parametrize("own_price_wins", [False, True])
@pytest.mark.parametrize("cached_before", [(), (True,), (False,), (False, True)])
def test_a_refusal_from_the_response_cache_costs_nothing_though_its_provider_stated_a_cost(
    monkeypatch: pytest.MonkeyPatch, cached_before: tuple[bool, ...], own_price_wins: bool
) -> None:
    from litellm.utils import _schedule_async_success_logging

    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", own_price_wins)
    rates: Final = {"input_cost_per_token": 0.002, "output_cost_per_token": 0.004}
    monkeypatch.setitem(litellm.model_cost, "priced-deployment", {**rates, "litellm_provider": "edenai"})
    now: Final = datetime.datetime.now()
    refused: Final = {**_upstream_messages_reply({"input_tokens": 11, "output_tokens": 2}), "cost": 0.03}
    logging_obj: Final = _logging_obj_answered_by(refused, False, "edenai")
    logging_obj.update_from_kwargs(
        kwargs={},
        optional_params={},
        litellm_params={**rates, "metadata": {"model_info": {"id": "priced-deployment", **rates}}},
    )
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    for cached in (*cached_before, True):
        logging_obj.model_call_details["cache_hit"] = cached
        if not cached:
            logging_obj.record_upstream_charge(0.03)
        _schedule_async_success_logging(logging_obj, refused, now, now, cached)
        if cached_before:
            logging_obj.record_tool_loop_reply(refused)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx(
        [0.0 if cached else 0.03 for cached in (*cached_before, True)]
    )


@pytest.mark.parametrize("failed_after_a_tool_round", [False, True])
def test_the_route_price_of_a_failed_attempt_does_not_price_the_refusal_of_the_next_one(
    failed_after_a_tool_round: bool,
) -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    refused: Final = _upstream_messages_reply({"input_tokens": 11, "output_tokens": 2})
    logging_obj: Final = _logging_obj_answered_by(refused, False, "edenai")
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    logging_obj.record_route_cost(0.5)
    if failed_after_a_tool_round:
        _schedule_async_success_logging(logging_obj, refused, now, now, False)
        logging_obj.record_tool_loop_reply(refused)
    logging_obj.carry_failed_attempt_usage()
    logging_obj.record_upstream_charge(0.03)
    _schedule_async_success_logging(logging_obj, refused, now, now, False)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    earlier: Final = [0.5] if failed_after_a_tool_round else []
    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx([*earlier, 0.03])


@pytest.mark.parametrize("charge", [None, 0.03])
def test_a_refusal_after_a_failed_bridged_tool_round_is_billed_for_its_own_tokens(charge: float | None) -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    refused: Final = _upstream_messages_reply({"input_tokens": 11, "output_tokens": 2})
    logging_obj: Final = _logging_obj_answered_by(refused, False, "edenai" if charge else "anthropic")
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    bridged: Final = ModelResponse(usage=Usage(prompt_tokens=100, completion_tokens=5, total_tokens=105))
    bridged._hidden_params = {"response_cost": 0.5}
    logging_obj.record_bridged_model_response(bridged)
    first_round: Final = _upstream_messages_reply({"input_tokens": 100, "output_tokens": 5})
    _schedule_async_success_logging(logging_obj, first_round, now, now, False)
    logging_obj.record_tool_loop_reply(first_round)
    logging_obj.carry_failed_attempt_usage()
    if charge is None:
        logging_obj.record_route_cost(0.07)
    else:
        logging_obj.record_upstream_charge(charge)
    _schedule_async_success_logging(logging_obj, refused, now, now, False)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    owed: Final = [(usage.total_tokens, cost) for usage, cost in logging_obj.failed_attempts_owed_on_success]
    assert owed == [(105, 0.5), (13, pytest.approx(charge or 0.07))]


def test_two_failed_attempts_are_both_owed_on_top_of_the_answer() -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    reply: Final = _upstream_messages_reply({"input_tokens": 1000, "output_tokens": 200})
    logging_obj: Final = _logging_obj_answered_by(reply, False, "anthropic")
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    logging_obj.record_route_cost(0.5)
    for provider, charge in (("anthropic", None), ("edenai", 0.03)):
        logging_obj.model_call_details["custom_llm_provider"] = provider
        if charge is not None:
            logging_obj.record_upstream_charge(charge)
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
        logging_obj.carry_failed_attempt_usage()
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    alone: Final = _logging_obj_answered_by(reply, False, "anthropic").response_cost_calculator(result=reply)
    logging_obj._success_handler_helper_fn(result=reply)

    payload: Final = logging_obj.model_call_details["standard_logging_object"]
    assert payload["total_tokens"] == 3600
    assert payload["response_cost"] == pytest.approx(0.5 + 0.03 + alone)


def test_a_free_refusal_the_route_priced_does_not_hide_the_stated_cost_of_the_next_one() -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    refused: Final = _upstream_messages_reply({"input_tokens": 11, "output_tokens": 2})
    logging_obj: Final = _logging_obj_answered_by(refused, False, "anthropic")
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    logging_obj.cost_breakdown = {"original_cost": 0.001, "discount_percent": 1.0, "total_cost": 0.0}
    logging_obj.record_route_cost(0.0)
    _schedule_async_success_logging(logging_obj, refused, now, now, False)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    logging_obj.model_call_details["custom_llm_provider"] = "edenai"
    logging_obj.model = "unpriced-model"
    logging_obj.record_upstream_charge(0.03)
    _schedule_async_success_logging(logging_obj, refused, now, now, False)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == [0.0, 0.03]


def test_the_stated_cost_of_every_tool_round_is_owed_when_the_next_call_fails() -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    reply: Final = _upstream_messages_reply({"input_tokens": 11, "output_tokens": 2})
    logging_obj: Final = _logging_obj_answered_by(reply, False, "edenai")
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    for charge in (0.03, 0.04):
        logging_obj.record_upstream_charge(charge)
        _schedule_async_success_logging(logging_obj, reply, now, now, False)
        logging_obj.record_tool_loop_reply(reply)
    logging_obj.carry_failed_attempt_usage()

    assert [cost for _, cost in logging_obj.failed_attempts_owed_on_success] == pytest.approx([0.03, 0.04])


def test_the_row_of_an_answer_with_a_stated_cost_shows_what_the_discarded_reply_added() -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    refused: Final = {
        **_upstream_messages_reply({"input_tokens": 100, "output_tokens": 5}),
        "model": "claude-haiku-5-5",
    }
    logging_obj: Final = _logging_obj_answered_by(refused, False, "anthropic")
    logging_obj.stream = False
    logging_obj.defer_async_logging = True
    logging_obj.response_cost_calculator(result=refused, litellm_model_name="claude-haiku-5-5")
    _schedule_async_success_logging(logging_obj, refused, now, now, False)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)
    owed: Final = sum(cost for _, cost in logging_obj.failed_attempts_owed_on_success)
    logging_obj.model_call_details["custom_llm_provider"] = "edenai"
    logging_obj.record_upstream_charge(0.5)
    logging_obj._success_handler_helper_fn(result=_upstream_messages_reply({"input_tokens": 12, "output_tokens": 7}))

    breakdown: Final = logging_obj.model_call_details["standard_logging_object"]["cost_breakdown"]
    assert owed > 0
    assert breakdown["total_cost"] == pytest.approx(0.5 + owed)
    assert breakdown["additional_costs"]["failed_attempts_cost"] == pytest.approx(owed)


def test_a_tool_loop_an_ordinary_error_ended_is_not_charged_for_a_later_refusal() -> None:
    from litellm.utils import _schedule_async_success_logging

    now: Final = datetime.datetime.now()
    logging_obj: Final = _messages_call_after_a_discarded_reply(route_cost=0.5, content_policy_fallback=False)
    logging_obj.record_tool_loop_reply(_upstream_messages_reply({"input_tokens": 10, "output_tokens": 1}))
    logging_obj.carry_failed_attempt_usage()
    owed_before: Final = logging_obj.failed_attempts_owed_on_success
    refused: Final = ModelResponse(model="claude-haiku-5-5", usage=Usage(prompt_tokens=20, total_tokens=20))
    _schedule_async_success_logging(logging_obj, refused, now, now, False)
    logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)

    assert [usage.prompt_tokens for usage, _ in logging_obj.failed_attempts_owed_on_success[len(owed_before) :]] == [20]


def test_a_discarded_reply_is_still_billed_when_the_answer_reports_no_usage() -> None:
    logging_obj: Final = _messages_call_after_a_discarded_reply(route_cost=0.5, content_policy_fallback=True)
    logging_obj.model_call_details["custom_llm_provider"] = "deepseek"
    answer: Final = {**_upstream_messages_reply({}), "model": "deepseek-chat", "usage": None}

    for _ in range(2):
        logging_obj._success_handler_helper_fn(result=dict(answer))
        payload = logging_obj.model_call_details["standard_logging_object"]
        assert (payload["prompt_tokens"], payload["response_cost"]) == (9, pytest.approx(0.5))


def _upstream_messages_reply(usage: Mapping[str, object], message_id: str | None = None) -> dict[str, object]:
    return {
        **({} if message_id is None else {"id": message_id}),
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": "answer"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": dict(usage),
    }


def _logging_obj_answered_by(
    upstream_reply: Mapping[str, object], served_agentic_follow_up: bool, custom_llm_provider: str = "bedrock"
) -> LitellmLogging:
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.optional_params = {}
    logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
    logging_obj.model_call_details["httpx_response"] = httpx.Response(
        200, json=dict(upstream_reply), request=httpx.Request("POST", "https://upstream.test/v1/messages")
    )
    if served_agentic_follow_up:
        logging_obj.record_served_agentic_follow_up()
    return logging_obj


def test_websearch_first_round_spend_row_keeps_its_own_id_when_the_follow_up_reply_is_served() -> None:
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_spend_logs_id

    first_round: Final = _upstream_messages_reply({"input_tokens": 100, "output_tokens": 10}, "msg_first_round")
    follow_up: Final = _upstream_messages_reply({"input_tokens": 300, "output_tokens": 30}, "msg_follow_up")

    first_row: Final = _logging_obj_answered_by(first_round, True)._anthropic_messages_logged_response(
        result=dict(follow_up)
    )
    follow_up_row: Final = _logging_obj_answered_by(follow_up, False)._anthropic_messages_logged_response(
        result=dict(follow_up)
    )

    first_usage: Final = first_row.model_dump()["usage"]
    assert (first_usage["prompt_tokens"], first_usage["completion_tokens"]) == (100, 10)
    assert get_spend_logs_id("anthropic_messages", first_row.model_dump(), {"litellm_call_id": "first"}) == (
        "msg_first_round"
    )
    assert get_spend_logs_id("anthropic_messages", follow_up_row.model_dump(), {"litellm_call_id": "follow"}) == (
        "msg_follow_up"
    )


@pytest.mark.parametrize(
    ("upstream_id", "served_agentic_follow_up"),
    [
        pytest.param("msg_native", False, id="post_call_hook_replaced_the_served_reply"),
        pytest.param(None, True, id="follow_up_served_and_upstream_reply_has_no_id"),
    ],
)
def test_anthropic_messages_spend_row_keeps_the_served_id(
    upstream_id: str | None, served_agentic_follow_up: bool
) -> None:
    upstream: Final = _upstream_messages_reply({"input_tokens": 12, "output_tokens": 7}, upstream_id)
    served: Final = _upstream_messages_reply({"input_tokens": 12, "output_tokens": 7}, "msg_served")

    logged: Final = _logging_obj_answered_by(upstream, served_agentic_follow_up)._anthropic_messages_logged_response(
        result=served
    )

    assert logged.id == "msg_served"


def test_websearch_first_round_spend_row_bills_the_first_upstream_reported_cost() -> None:
    from litellm.litellm_core_utils.core_helpers import RESPONSE_COST_HEADER

    first_round: Final = _upstream_messages_reply(
        {"input_tokens": 100, "output_tokens": 10, "opencode": {"list_cost": 0.25}}, "msg_first_round"
    )
    follow_up: Final = _upstream_messages_reply(
        {"input_tokens": 300, "output_tokens": 30, "opencode": {"list_cost": 1.5}}, "msg_follow_up"
    )

    first_row: Final = _logging_obj_answered_by(first_round, True, "opencode_go")._anthropic_messages_logged_response(
        result=follow_up
    )

    assert first_row.hidden_params["additional_headers"][RESPONSE_COST_HEADER] == 0.25


@pytest.mark.parametrize(
    "compaction_block",
    [
        {"type": "compaction", "content": "Summary of the chat so far.", "signature": "sig-abc"},
        {"type": "compaction", "signature": "sig-abc"},
    ],
    ids=["with_summary", "without_content"],
)
def test_handle_anthropic_messages_response_logging_reparses_a_served_compaction_response(
    compaction_block: dict[str, str],
):
    logging_obj = _anthropic_messages_logging_obj()
    logging_obj.optional_params = {}

    logged = logging_obj._handle_anthropic_messages_response_logging(
        result={
            "id": "msg_compacted",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [compaction_block],
            "stop_reason": "compaction",
            "stop_sequence": None,
            "usage": {"input_tokens": 410, "output_tokens": 95},
        }
    )

    assert isinstance(logged, ModelResponse)
    assert logged.id == "msg_compacted"
    assert logged.usage.prompt_tokens == 410
    assert logged.usage.completion_tokens == 95
    assert logged.choices[0].message.provider_specific_fields["compaction_blocks"] == [compaction_block]


_WEB_SEARCH_REPLY: Final = (
    {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "weather"}},
    {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": [{"type": "web_search_result", "url": "https://example.com", "title": "Weather"}],
    },
    {"type": "text", "text": "It is sunny."},
)


@pytest.mark.parametrize(
    ("content", "stop_reason"),
    [
        (list(_WEB_SEARCH_REPLY), "end_turn"),
        (list(_WEB_SEARCH_REPLY), "pause_turn"),
        ([{"type": "text", "text": "The context window is full."}], "model_context_window_exceeded"),
        (
            [
                {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "lookup", "server_name": "docs", "input": {}},
                {
                    "type": "mcp_tool_result",
                    "tool_use_id": "mcptoolu_1",
                    "is_error": False,
                    "content": [{"type": "text", "text": "ok"}],
                },
                {"type": "text", "text": "Found it."},
            ],
            "end_turn",
        ),
        ([{"type": "container_upload", "file_id": "file_1"}, {"type": "text", "text": "Uploaded."}], "end_turn"),
    ],
    ids=["web_search", "pause_turn", "model_context_window_exceeded", "mcp_tool_use", "container_upload"],
)
def test_handle_anthropic_messages_response_logging_bills_a_served_server_tool_response(
    content: list[dict[str, object]], stop_reason: str
):
    logging_obj = _anthropic_messages_logging_obj()
    logging_obj.optional_params = {}

    logged = logging_obj._handle_anthropic_messages_response_logging(
        result={
            "id": "msg_server_tools",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1200, "output_tokens": 80},
        }
    )

    assert isinstance(logged, ModelResponse)
    assert logged.id == "msg_server_tools"
    assert logged.usage.prompt_tokens == 1200
    assert logged.usage.completion_tokens == 80
    assert logged.choices[0].message.content == content[-1]["text"]


def test_handle_anthropic_messages_response_logging_passes_model_response_through():
    """Anthropic-native path already yields a ModelResponse; it must be returned unchanged."""
    logging_obj = _anthropic_messages_logging_obj()
    model_response = ModelResponse()
    assert logging_obj._handle_anthropic_messages_response_logging(result=model_response) is model_response


def test_handle_anthropic_messages_response_logging_logs_the_response_inside_a_replayed_stream():
    """A web-search-only Messages stream is served as a replay of a finished response, and success
    logging is handed that replay, so it must log the response inside it and leave the caller's
    stream unread."""
    from litellm.llms.anthropic.messages.native.fake_stream_iterator import FakeAnthropicMessagesStreamIterator

    logging_obj = _anthropic_messages_logging_obj()
    logging_obj.optional_params = {}
    stream = FakeAnthropicMessagesStreamIterator(
        response={
            "id": "msg_replayed",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "fake search result"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 7},
        }
    )

    logged = logging_obj._handle_anthropic_messages_response_logging(result=stream)

    assert logged.id == "msg_replayed"
    assert logged.choices[0].message.content == "fake search result"
    assert (logged.usage.prompt_tokens, logged.usage.completion_tokens) == (12, 7)
    assert b"fake search result" in b"".join(stream)


def test_anthropic_messages_logged_response_tolerates_a_stream_that_assembled_nothing():
    """A /v1/messages stream whose upstream yielded no chunks assembles to None; the spend
    row must still land under the message id the caller was served instead of crashing."""
    logging_obj = _anthropic_messages_logging_obj()
    logging_obj.record_streamed_anthropic_message_id("msg_served")

    result = logging_obj._anthropic_messages_logged_response(result=None)

    assert isinstance(result, ModelResponse)
    assert result.id == "msg_served"
    assert result.model == "openai/my-local"


def test_handle_anthropic_messages_response_logging_degrades_on_unparseable_responses_payload():
    """If the Responses translation raises (eg. empty output on an incomplete response),
    the row must still land: a minimal ModelResponse with model + usage is returned."""
    from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse

    logging_obj = _anthropic_messages_logging_obj()
    empty = ResponsesAPIResponse(
        id="resp-empty",
        created_at=1700000000,
        output=[],
        usage=ResponseAPIUsage(input_tokens=4, output_tokens=0, total_tokens=4),
    )

    result = logging_obj._handle_anthropic_messages_response_logging(result=empty)

    assert isinstance(result, ModelResponse)
    assert result.model == "openai/my-local"
    assert result.usage.prompt_tokens == 4  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "output",
    [[], [{"type": "reasoning", "id": "rs_1", "status": "completed", "summary": []}]],
    ids=["empty", "reasoning-only"],
)
def test_degraded_responses_payload_keeps_the_served_service_tier_price(
    output: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
):
    from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse

    rates: Final = {
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 4e-06,
        "input_cost_per_token_flex": 5e-07,
        "output_cost_per_token_flex": 2e-06,
    }
    monkeypatch.setitem(
        litellm.model_cost, "flex-fallback-model", {"litellm_provider": "openai", "mode": "responses", **rates}
    )
    degraded: Final = _anthropic_messages_logging_obj()._handle_anthropic_messages_response_logging(
        result=ResponsesAPIResponse(
            id="resp-flex",
            created_at=1700000000,
            status="completed",
            output=output,
            service_tier="flex",
            usage=ResponseAPIUsage(input_tokens=100, output_tokens=50, total_tokens=150),
        )
    )

    assert degraded.choices == [] or degraded.choices[0].message.content in (None, "")  # type: ignore[union-attr]
    assert litellm.completion_cost(completion_response=degraded, model="flex-fallback-model") == pytest.approx(
        100 * rates["input_cost_per_token_flex"] + 50 * rates["output_cost_per_token_flex"]
    )


class _SuccessCapturingLogger(CustomLogger):
    """Records the success payload. success_payload is populated only in
    async_log_success_event, so it stays None when the buggy no-op
    async_log_stream_event path runs for streaming."""

    def __init__(self):
        super().__init__()
        self.success_payload = None
        self.success_calls = 0
        self.stream_event_calls = 0

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.success_calls += 1
        self.success_payload = kwargs.get("standard_logging_object")

    async def async_log_stream_event(self, kwargs, response_obj, start_time, end_time):
        self.stream_event_calls += 1


def _responses_stream_sse_bytes():
    """A full Responses stream: an opened message item, two text deltas, then the
    terminal response.completed carrying usage. Exercises mid-stream delta handling
    in addition to end-of-stream success logging."""
    import json

    events = [
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": "msg-1",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        },
        {
            "type": "response.output_text.delta",
            "item_id": "msg-1",
            "output_index": 0,
            "content_index": 0,
            "delta": "hello ",
            "sequence_number": 2,
        },
        {
            "type": "response.output_text.delta",
            "item_id": "msg-1",
            "output_index": 0,
            "content_index": 0,
            "delta": "world",
            "sequence_number": 3,
        },
        {
            "type": "response.completed",
            "sequence_number": 4,
            "response": _responses_api_response_with_text("hello world").model_dump(),
        },
    ]
    return [f"data: {json.dumps(e)}\n\n".encode("utf-8") for e in events]


def _fake_streaming_responses_http_response():
    sse_chunks = _responses_stream_sse_bytes()

    async def aiter_bytes(*args, **kwargs):
        for chunk in sse_chunks:
            yield chunk

    resp = MagicMock()
    resp.status_code = 200
    resp.headers = {}
    resp.aiter_bytes = aiter_bytes
    return resp


def _chunk_text(chunk):
    if isinstance(chunk, (bytes, bytearray)):
        return chunk.decode("utf-8", "ignore")
    return str(chunk)


async def _drain_until_logged(logger, max_iter=30):
    for _ in range(max_iter):
        if logger.success_payload is not None:
            break
        await asyncio.sleep(0.1)


@pytest.mark.asyncio
async def test_streaming_anthropic_messages_openai_bridge_fires_success_logging(
    monkeypatch,
):
    """Regression for #28595 / #28943. The existing tests above call
    _handle_anthropic_messages_response_logging directly; they do not cover the
    streaming wiring that originally broke. Drive a real streaming
    anthropic_messages call routed to the OpenAI Responses backend (upstream SSE
    mocked) and assert the bridge surfaces delta chunks and fires success logging
    exactly once with real cost. On the broken version the stream ran but only the
    no-op async_log_stream_event was called, so success_payload stayed None and the
    SpendLogs row never landed."""
    logger = _SuccessCapturingLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])

    chunks = []
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new=AsyncMock(return_value=_fake_streaming_responses_http_response()),
    ):
        stream = await litellm.anthropic_messages(
            model="openai/gpt-4o",
            api_key="sk-test-28595",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=16,
            stream=True,
        )
        async for chunk in stream:  # logging fires on stream end; must drain fully
            chunks.append(chunk)

    await _drain_until_logged(logger)

    assert chunks, "stream yielded no chunks"
    assert any("content_block_delta" in _chunk_text(c) for c in chunks), (
        "no delta chunks surfaced; the streaming text deltas were not forwarded"
    )
    assert logger.success_payload is not None, (
        "async_log_success_event never fired for streaming /v1/messages -> openai "
        "Responses bridge; the no-op stream path dropped the spend row"
    )
    assert logger.success_calls == 1, "bridge call must log success exactly once"
    assert logger.success_payload["response_cost"] > 0
    assert logger.success_payload["call_type"] == "anthropic_messages"


def test_failure_handler_records_recovered_partial_spend(logging_obj):
    """A stream interrupted mid-flight still billed the provider for the chunks
    already delivered. When the router stashes that recovered usage as
    ``combined_usage_object`` and pre-computes ``response_cost``, the failure
    handler must preserve them so the failure row carries the real partial
    spend instead of zero.
    """
    from litellm.types.utils import Usage

    logging_obj.model_call_details["combined_usage_object"] = Usage(
        prompt_tokens=17, completion_tokens=9, total_tokens=26
    )
    logging_obj.model_call_details["response_cost"] = 0.00012

    logging_obj._failure_handler_helper_fn(
        exception=Exception("Connection lost"),
        traceback_exception="Traceback ...",
    )

    payload = logging_obj.model_call_details["standard_logging_object"]
    assert payload["status"] == "failure"
    assert payload["response_cost"] == 0.00012
    assert payload["prompt_tokens"] == 17
    assert payload["completion_tokens"] == 9
    assert payload["total_tokens"] == 26


def test_failure_handler_zeroes_spend_without_recovered_usage(logging_obj):
    """A failure with no recovered partial usage keeps the existing behavior of
    recording zero spend, so the partial-spend preservation does not leak into
    ordinary failures.
    """
    logging_obj._failure_handler_helper_fn(
        exception=Exception("boom"),
        traceback_exception="Traceback ...",
    )

    payload = logging_obj.model_call_details["standard_logging_object"]
    assert payload["status"] == "failure"
    assert payload["response_cost"] == 0
    assert payload["total_tokens"] == 0


def test_failure_after_earlier_rounds_bills_only_the_failed_round_when_it_priced_no_breakdown(
    logging_obj: LitellmLogging,
) -> None:
    earlier_breakdown: Final = CostBreakdown(total_cost=0.3, margin_fixed_amount=0.1)
    logging_obj.cost_breakdown = earlier_breakdown
    logging_obj.model_call_details["litellm_params"] = {}

    logging_obj.record_failure_after_earlier_rounds(
        BilledRoundsSpend(Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7), 0.3, earlier_breakdown),
        Usage(prompt_tokens=7, completion_tokens=0, total_tokens=7),
        0.0,
    )
    logging_obj.failure_handler(litellm.ServiceUnavailableError("503", "anthropic", "claude"), "tb")

    row: Final = logging_obj.model_call_details["standard_logging_object"]
    assert (row["prompt_tokens"], row["completion_tokens"]) == (7, 0)
    assert row["response_cost"] == pytest.approx(0.0)
    assert row.get("cost_breakdown") is None or row["cost_breakdown"]["total_cost"] == pytest.approx(0.0)


def test_set_cost_breakdown_stores_reasoning_cost():
    """reasoning_cost is stored only when positive, mirroring the cache-cost fields."""
    from datetime import datetime

    logging_obj = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime.now(),
        litellm_call_id="reasoning-cost-set",
        function_id="f",
    )
    logging_obj.set_cost_breakdown(
        input_cost=0.001,
        output_cost=0.002,
        total_cost=0.003,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
        reasoning_cost=0.0005,
    )
    assert logging_obj.cost_breakdown["reasoning_cost"] == 0.0005

    no_reasoning = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime.now(),
        litellm_call_id="reasoning-cost-absent",
        function_id="f",
    )
    no_reasoning.set_cost_breakdown(
        input_cost=0.001,
        output_cost=0.002,
        total_cost=0.003,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
    )
    assert "reasoning_cost" not in no_reasoning.cost_breakdown


def _build_payload_for_media_response(logging_obj, init_response_obj, kwargs=None):
    import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    now = datetime.datetime.now()
    return get_standard_logging_object_payload(
        kwargs=kwargs or {"litellm_call_id": "media-call-id", "model": "test-model", "messages": []},
        init_response_obj=init_response_obj,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )


def test_image_response_sets_output_image_count_on_usage_object(logging_obj):
    """Generated-image count must land on metadata.usage_object for callbacks (e.g. Prometheus)."""
    from litellm.types.utils import ImageResponse

    response = ImageResponse(created=1, data=[{"url": "https://img/1"}, {"url": "https://img/2"}])

    payload = _build_payload_for_media_response(logging_obj, response)

    assert payload is not None
    assert payload["metadata"]["usage_object"]["output_image_count"] == 2


def test_output_image_count_survives_message_redaction(logging_obj, monkeypatch):
    """Redaction replaces the ImageResponse body, so the count must be captured pre-redaction."""
    import litellm
    from litellm.types.utils import ImageResponse

    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    response = ImageResponse(created=1, data=[{"url": "https://img/1"}])

    payload = _build_payload_for_media_response(logging_obj, response)

    assert payload is not None
    assert payload["response"] == {"text": "redacted-by-litellm"}
    assert payload["metadata"]["usage_object"]["output_image_count"] == 1


def test_non_image_response_has_no_output_image_count(logging_obj):
    payload = _build_payload_for_media_response(
        logging_obj, {"id": "chatcmpl-1", "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
    )

    assert payload is not None
    assert "output_image_count" not in payload["metadata"]["usage_object"]


def test_zero_token_video_usage_preserves_duration_seconds(logging_obj):
    """Video usage bills by duration; the payload must keep duration_seconds even with zero tokens."""
    payload = _build_payload_for_media_response(logging_obj, {"id": "video-1", "usage": {"duration_seconds": 4.0}})

    assert payload is not None
    assert payload["metadata"]["usage_object"]["duration_seconds"] == 4.0
    assert payload["total_tokens"] == 0
    assert payload["completion_tokens"] == 0


INTERACTIONS_USAGE_BLOCK = {
    "total_tokens": 175,
    "total_input_tokens": 100,
    "input_tokens_by_modality": [{"modality": "text", "tokens": 100}],
    "total_cached_tokens": 0,
    "total_output_tokens": 50,
    "output_tokens_by_modality": [{"modality": "text", "tokens": 50}],
    "total_tool_use_tokens": 0,
    "total_thought_tokens": 25,
}


def _interactions_logging_obj(stream: bool, call_type: str = "acreate"):
    logging_obj = LitellmLogging(
        model="gemini-2.5-flash",
        messages=[],
        stream=stream,
        call_type=call_type,
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc).timestamp(),
        litellm_call_id="interactions-call-id",
        function_id="interactions-fn-id",
    )
    logging_obj.update_environment_variables(
        litellm_params={},
        optional_params={},
        model="gemini-2.5-flash",
        custom_llm_provider="gemini",
        input="hi",
    )
    return logging_obj


@pytest.mark.parametrize("call_type", ["create", "acreate", "create_interaction", "acreate_interaction"])
def test_interactions_response_is_recognized_for_logging(call_type):
    from litellm.types.interactions import InteractionsAPIResponse

    logging_obj = _interactions_logging_obj(stream=False, call_type=call_type)
    response = InteractionsAPIResponse(
        id="interactions/abc",
        model="gemini-2.5-flash",
        status="completed",
        usage=dict(INTERACTIONS_USAGE_BLOCK),
    )
    assert logging_obj._is_recognized_call_type_for_logging(logging_result=response) is True


@pytest.mark.parametrize("call_type", ["create", "acreate", "create_interaction", "acreate_interaction"])
def test_a_completed_interaction_that_reports_no_usage_is_recognized_for_logging(call_type):
    from litellm.types.interactions import InteractionsAPIResponse

    logging_obj = _interactions_logging_obj(stream=False, call_type=call_type)
    response = InteractionsAPIResponse(
        model="lyria-3-clip-preview",
        status="completed",
        outputs=[{"type": "audio", "mime_type": "audio/mpeg", "data": "c29uZw=="}],
    )

    assert logging_obj._is_recognized_call_type_for_logging(logging_result=response) is True


@pytest.mark.parametrize("call_type", ["acreate", "acreate_interaction"])
def test_in_progress_background_create_is_not_billed(call_type):
    import datetime as dt

    from litellm.types.interactions import InteractionsAPIResponse

    logging_obj = _interactions_logging_obj(stream=False, call_type=call_type)
    response = InteractionsAPIResponse(id="interactions/abc", model="gemini-2.5-flash", status="in_progress")

    assert logging_obj._is_recognized_call_type_for_logging(logging_result=response) is False

    logging_obj._success_handler_helper_fn(
        result=response,
        start_time=dt.datetime.now(),
        end_time=dt.datetime.now(),
        cache_hit=False,
    )

    assert logging_obj.model_call_details.get("response_cost") is None
    assert logging_obj.model_call_details.get("standard_logging_object") is None


@pytest.mark.asyncio
async def test_background_interaction_completion_rebills_after_in_progress_success(monkeypatch: pytest.MonkeyPatch):
    import datetime as dt
    from concurrent.futures import ThreadPoolExecutor
    from queue import SimpleQueue

    from litellm.types.interactions import InteractionsAPIResponse

    events: Final[SimpleQueue[tuple[object, object]]] = SimpleQueue()
    logged: Final = threading.Event()

    class SyncRecorder(CustomLogger):
        def log_success_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: dt.datetime,
            end_time: dt.datetime,
        ) -> None:
            events.put((response_obj, kwargs.get("response_cost")))
            logged.set()

    monkeypatch.setattr(litellm, "success_callback", [SyncRecorder()])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(litellm_logging, "executor", pool)
        logging_obj = _interactions_logging_obj(stream=False)
        in_progress = InteractionsAPIResponse(id="interactions/abc", model="gemini-2.5-flash", status="in_progress")
        await logging_obj.async_success_handler(
            result=in_progress,
            start_time=dt.datetime.now(),
            end_time=dt.datetime.now(),
        )

        assert await asyncio.to_thread(logged.wait, 10)
        assert logging_obj.model_call_details.get("response_cost") is None
        assert logging_obj.should_run_logging(event_type="async_success") is False

        completed = InteractionsAPIResponse(
            id="interactions/abc",
            model="gemini-2.5-flash",
            status="completed",
            steps=[],
            usage=dict(INTERACTIONS_USAGE_BLOCK),
        )
        await logging_obj.async_log_background_interaction_completion(result=completed)

        assert logging_obj.model_call_details["response_cost"] > 0
        assert logging_obj.model_call_details["standard_logging_object"]["total_tokens"] == 175

    assert events.qsize() == 2
    assert events.get_nowait() == (in_progress, None)
    assert events.get_nowait() == (completed, logging_obj.model_call_details["response_cost"])


@pytest.mark.asyncio
async def test_background_interaction_completion_prices_the_settled_body_itself():
    """
    The poll fetches the settled body through its own client call, which
    prices it against a throwaway logging object holding none of this
    request's deployment context. Adopting that price would bill a
    custom-priced deployment at the wrong rate, and it would also satisfy the
    "already calculated" shortcut and skip repricing, leaving the breakdown at
    the zeros the usage-less create stamped and writing those to the spend log.
    """
    import datetime as dt

    from litellm.types.interactions import InteractionsAPIResponse

    logging_obj = _interactions_logging_obj(stream=False)
    in_progress = InteractionsAPIResponse(id="interactions/abc", model="gemini-2.5-flash", status="in_progress")
    await logging_obj.async_success_handler(
        result=in_progress,
        start_time=dt.datetime.now(),
        end_time=dt.datetime.now(),
    )

    completed = InteractionsAPIResponse(
        id="interactions/abc",
        model="gemini-2.5-flash",
        status="completed",
        steps=[],
        usage=dict(INTERACTIONS_USAGE_BLOCK),
    )
    completed._hidden_params = {"response_cost": 99.0}

    await logging_obj.async_log_background_interaction_completion(result=completed)

    response_cost = logging_obj.model_call_details["response_cost"]
    assert response_cost != 99.0
    assert response_cost > 0

    cost_breakdown = logging_obj.model_call_details["standard_logging_object"]["cost_breakdown"]
    assert cost_breakdown["total_cost"] == response_cost
    assert cost_breakdown["input_cost"] > 0
    assert cost_breakdown["output_cost"] > 0


@pytest.mark.asyncio
async def test_background_interaction_completion_lets_otel_emit_the_cost_span():
    """
    OTEL, and every integration that derives from it, dedupes span emission on
    a marker kept in the request's own metadata. The in-progress create claims
    that marker, so without clearing it the settled completion, the only event
    carrying usage and cost, is discarded as a duplicate and every
    OTEL-family backend shows the interaction as a span with no cost at all.
    """
    import datetime as dt

    from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
    from litellm.types.interactions import InteractionsAPIResponse

    otel = OpenTelemetry(config=OpenTelemetryConfig(exporter="console"))
    logging_obj = _interactions_logging_obj(stream=False)
    in_progress = InteractionsAPIResponse(id="interactions/abc", model="gemini-2.5-flash", status="in_progress")
    await logging_obj.async_success_handler(
        result=in_progress,
        start_time=dt.datetime.now(),
        end_time=dt.datetime.now(),
    )

    assert otel._emit_once(logging_obj.model_call_details, "success") is True
    assert otel._emit_once(logging_obj.model_call_details, "success") is False

    completed = InteractionsAPIResponse(
        id="interactions/abc",
        model="gemini-2.5-flash",
        status="completed",
        steps=[],
        usage=dict(INTERACTIONS_USAGE_BLOCK),
    )
    await logging_obj.async_log_background_interaction_completion(result=completed)

    assert otel._emit_once(logging_obj.model_call_details, "success") is True


@pytest.mark.parametrize(
    "call_type",
    ["aget", "get", "aget_interaction", "adelete_interaction", "acancel_interaction"],
)
def test_interactions_get_poll_is_not_billed(call_type):
    import datetime as dt

    from litellm.types.interactions import InteractionsAPIResponse

    logging_obj = _interactions_logging_obj(stream=False, call_type=call_type)
    response = InteractionsAPIResponse(
        id="interactions/abc",
        model="gemini-2.5-flash",
        status="completed",
        steps=[],
        usage=dict(INTERACTIONS_USAGE_BLOCK),
    )

    assert logging_obj._is_recognized_call_type_for_logging(logging_result=response) is False

    logging_obj._success_handler_helper_fn(
        result=response,
        start_time=dt.datetime.now(),
        end_time=dt.datetime.now(),
        cache_hit=False,
    )

    assert logging_obj.model_call_details.get("response_cost") is None
    assert logging_obj.model_call_details.get("standard_logging_object") is None


def test_non_streaming_interactions_success_sets_response_cost_and_usage():
    import datetime as dt

    from litellm.types.interactions import InteractionsAPIResponse

    logging_obj = _interactions_logging_obj(stream=False)
    response = InteractionsAPIResponse(
        id="interactions/abc",
        model="gemini-2.5-flash",
        status="completed",
        steps=[],
        usage=dict(INTERACTIONS_USAGE_BLOCK),
    )

    logging_obj._success_handler_helper_fn(
        result=response,
        start_time=dt.datetime.now(),
        end_time=dt.datetime.now(),
        cache_hit=False,
    )

    assert logging_obj.model_call_details["response_cost"] > 0
    standard_logging_object = logging_obj.model_call_details["standard_logging_object"]
    assert standard_logging_object["prompt_tokens"] == 100
    assert standard_logging_object["completion_tokens"] == 75
    assert standard_logging_object["total_tokens"] == 175
    assert standard_logging_object["response_cost"] == logging_obj.model_call_details["response_cost"]


def test_assembled_streaming_response_from_completed_interaction_event():
    import datetime as dt

    from litellm.types.interactions import (
        InteractionsAPIResponse,
        InteractionsAPIStreamingResponse,
    )

    logging_obj = _interactions_logging_obj(stream=True)
    completed_event = InteractionsAPIStreamingResponse(
        event_type="interaction.completed",
        interaction={
            "id": "interactions/abc",
            "model": "gemini-2.5-flash",
            "status": "completed",
            "steps": [],
            "usage": dict(INTERACTIONS_USAGE_BLOCK),
        },
    )

    assembled = logging_obj._get_assembled_streaming_response(
        result=completed_event,
        start_time=dt.datetime.now(),
        end_time=dt.datetime.now(),
        is_async=True,
        streaming_chunks=[],
    )

    assert isinstance(assembled, InteractionsAPIResponse)
    assert assembled.usage == INTERACTIONS_USAGE_BLOCK

    in_progress_event = InteractionsAPIStreamingResponse(event_type="interaction.in_progress")
    assert (
        logging_obj._get_assembled_streaming_response(
            result=in_progress_event,
            start_time=dt.datetime.now(),
            end_time=dt.datetime.now(),
            is_async=True,
            streaming_chunks=[],
        )
        is None
    )


def test_assembled_streaming_response_from_legacy_completed_chunk():
    from litellm.types.interactions import (
        InteractionsAPIResponse,
        InteractionsAPIStreamingResponse,
    )

    legacy_chunk = InteractionsAPIStreamingResponse(
        event_type="interaction.complete",
        id="interactions/legacy",
        model="gemini-2.5-flash",
        status="completed",
        outputs=[],
        usage=dict(INTERACTIONS_USAGE_BLOCK),
    )

    assembled = LitellmLogging.assemble_completed_interaction_response(legacy_chunk)

    assert isinstance(assembled, InteractionsAPIResponse)
    assert assembled.id == "interactions/legacy"
    assert assembled.usage == INTERACTIONS_USAGE_BLOCK


def test_standard_logging_payload_maps_interactions_usage():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    usage = StandardLoggingPayloadSetup.get_usage_from_response_obj(
        response_obj={"usage": dict(INTERACTIONS_USAGE_BLOCK)}
    )

    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 75
    assert usage.total_tokens == 175


def test_pre_call_does_not_pin_request_in_module_state(logging_obj):
    """
    pre_call/post_call must not stash their locals (full messages, the Logging
    object, complete_input_dict) into module-level state. That pinned the most
    recent request's entire payload in memory for the life of the worker,
    which with multi-hundred-KB requests is a permanent per-worker leak.
    """
    litellm.error_logs.clear()
    big_input = [{"role": "user", "content": "x" * 10_000}]

    logging_obj.pre_call(input=big_input, api_key="sk-test")
    logging_obj.post_call(original_response='{"ok": true}', input=big_input, api_key="sk-test")

    assert litellm.error_logs == {}


def test_handle_anthropic_messages_response_logging_preserves_fast_mode_speed():
    """/v1/messages non-streaming rebuilds usage by re-transforming the raw Anthropic
    response. Anthropic's fast-mode multiplier is applied off ``usage.speed``, which the
    response body never carries, so the request's optional params have to be passed in or
    fast-mode spend is logged at the standard rate."""
    import httpx

    logging_obj = LitellmLogging(
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="anthropic_messages",
        start_time=time.time(),
        litellm_call_id="lit-5115",
        function_id="lit-5115",
    )
    logging_obj.optional_params = {"speed": "fast"}
    logging_obj.model_call_details["httpx_response"] = httpx.Response(
        status_code=200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-4-8",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1000, "cache_read_input_tokens": 200, "output_tokens": 100},
        },
    )

    result = logging_obj._handle_anthropic_messages_response_logging(result=None)

    assert getattr(result.usage, "speed", None) == "fast"


def test_handle_anthropic_messages_parsed_response_logging_preserves_fast_mode_speed():
    """The Rust messages bridge hands logging a parsed Anthropic response with no
    httpx_response in model_call_details, which routes through transform_parsed_response;
    the request's speed has to be threaded there too or rust-served fast-mode calls are
    logged at the standard rate."""
    logging_obj = LitellmLogging(
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="anthropic_messages",
        start_time=time.time(),
        litellm_call_id="lit-5115-rust",
        function_id="lit-5115-rust",
    )
    logging_obj.optional_params = {"speed": "fast"}

    result = logging_obj._handle_anthropic_messages_response_logging(
        result={
            "id": "msg_2",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-4-8",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1000, "cache_read_input_tokens": 200, "output_tokens": 100},
        }
    )

    assert getattr(result.usage, "speed", None) == "fast"


def test_logging_init_sets_trace_id(monkeypatch):
    """Logging.__init__() must call set_trace_id with self.litellm_trace_id."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("")

    log_obj = Logging(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=None,
        litellm_call_id="call-001",
        function_id="fn-001",
        kwargs={},
    )
    assert trace_id_var.get() == log_obj.litellm_trace_id


def test_logging_init_skips_stamping_when_correlation_logging_unsupported(monkeypatch):
    """supports_correlation_logging=False (what wrapper(), the sync entry
    point, always passes) must leave trace_id_var/session_id_var completely
    untouched, even though self.litellm_trace_id/litellm_session_id (the
    plain attributes used by StandardLoggingPayload) are still populated as
    usual - only the ambient contextvar stamping is gated."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("")
    session_id_var.set("")

    log_obj = Logging(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=None,
        litellm_call_id="call-sync-excluded",
        function_id="fn-sync-excluded",
        kwargs={"litellm_session_id": "should-not-be-stamped"},
        litellm_trace_id="should-not-be-stamped-either",
        supports_correlation_logging=False,
    )

    assert trace_id_var.get() == ""
    assert session_id_var.get() == ""
    # The plain attributes are unaffected - only the contextvar stamping is gated.
    assert log_obj.litellm_trace_id == "should-not-be-stamped-either"
    assert log_obj.litellm_session_id == "should-not-be-stamped"


def test_logging_init_skips_stamping_when_request_correlation_in_logs_disabled(monkeypatch):
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", False)
    trace_id_var.set("outer")
    session_id_var.set("outer-sid")
    try:
        with (
            patch(  # test-quality-ok: regression test verifies disabled stamping skips both setters
                "litellm.litellm_core_utils.litellm_logging.set_trace_id"
            ) as mock_set_trace_id,
            patch(  # test-quality-ok: regression test verifies disabled stamping skips both setters
                "litellm.litellm_core_utils.litellm_logging.set_session_id"
            ) as mock_set_session_id,
        ):
            log_obj = Logging(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "hi"}],
                stream=False,
                call_type="completion",
                start_time=None,
                litellm_call_id="call-disabled",
                function_id="fn-disabled",
                kwargs={"litellm_session_id": "disabled-session"},
                supports_correlation_logging=True,
            )

            assert trace_id_var.get() == "outer"
            assert session_id_var.get() == "outer-sid"
            assert log_obj._own_trace_id == "outer"
            mock_set_trace_id.assert_not_called()
            mock_set_session_id.assert_not_called()
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_logging_init_sets_session_id_when_provided(monkeypatch):
    """Logging.__init__() must call set_session_id when litellm_session_id is in kwargs."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    session_id_var.set("")

    Logging(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=None,
        litellm_call_id="call-002",
        function_id="fn-002",
        kwargs={"litellm_session_id": "my-session-99"},
    )
    assert session_id_var.get() == "my-session-99"


def test_logging_init_resets_session_id_to_empty_when_absent(monkeypatch):
    """When no session_id is in kwargs, Logging.__init__() must reset session_id_var to ""
    so a prior request's session_id does not leak into subsequent log records."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    session_id_var.set("preexisting-sid")

    Logging(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=None,
        litellm_call_id="call-003",
        function_id="fn-003",
        kwargs={},
    )
    assert session_id_var.get() == ""


def test_restore_correlation_context_resets_to_pre_call_value(monkeypatch):
    """_restore_correlation_context() must put trace_id_var/session_id_var back to
    whatever they were immediately before this Logging instance was constructed.
    This is the mechanism that prevents a nested call (e.g. a guardrail's own
    LLM-as-judge call sharing the same asyncio Task) from leaking its trace_id/
    session_id into the outer call's subsequent log lines."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace")
    session_id_var.set("outer-session")
    try:
        inner = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="inner-call",
            function_id="fn-inner",
            kwargs={"litellm_session_id": "inner-session"},
        )
        assert trace_id_var.get() == inner.litellm_trace_id
        assert session_id_var.get() == "inner-session"

        inner._restore_correlation_context()

        assert trace_id_var.get() == "outer-trace"
        assert session_id_var.get() == "outer-session"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_restore_correlation_context_safe_to_call_repeatedly(monkeypatch):
    """Calling _restore_correlation_context() more than once must not raise.

    It's deliberately NOT guarded against repeat calls: wrapper()'s finally
    block and a terminal handler (success_handler/failure_handler) can both
    end up calling it for the same instance, potentially from different
    asyncio Tasks - each call needs to take effect in its own Task's view of
    the contextvars, so repeat calls are expected, not just tolerated."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    log_obj = Logging(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=None,
        litellm_call_id="call-idempotent",
        function_id="fn-idempotent",
        kwargs={},
    )
    log_obj._restore_correlation_context()
    log_obj._restore_correlation_context()  # must not raise


def test_restore_correlation_context_does_not_resanitize(monkeypatch):
    from litellm._logging import _sanitize_correlation_id
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace")
    session_id_var.set("outer-session")
    try:
        log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="call-no-resanitize",
            function_id="fn-no-resanitize",
            kwargs={"litellm_session_id": "inner-session"},
        )

        with patch(  # test-quality-ok: regression test verifies restore avoids sanitization
            "litellm._logging._sanitize_correlation_id", wraps=_sanitize_correlation_id
        ) as mock_sanitize:
            log_obj._restore_correlation_context()

        mock_sanitize.assert_not_called()
        assert trace_id_var.get() == "outer-trace"
        assert session_id_var.get() == "outer-session"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


@pytest.mark.asyncio
async def test_restore_correlation_context_works_across_asyncio_task_boundary(monkeypatch):
    """_restore_correlation_context() must succeed even when it's called from a
    different asyncio Task than the one Logging.__init__() ran in - exactly what
    happens on litellm's real async success path, where async_success_handler is
    dispatched via asyncio.create_task / the global logging worker rather than
    awaited directly in the request's own task.

    A contextvars.Token can only be reset in the exact Context it was created in
    and raises ValueError otherwise (verified separately against raw contextvars,
    not just this codebase). The fix uses a plain set() of the captured pre-call
    value instead, which works regardless of which Task calls it. This test
    fails with a token-based implementation - the child task's reset() would
    raise, get silently swallowed, and leave the child's view unrestored - and
    passes with the value-based one.
    """
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-cross-task")
    session_id_var.set("outer-session-cross-task")
    try:
        # __init__ runs in THIS (outer) task's context.
        log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="acompletion",
            start_time=None,
            litellm_call_id="cross-task-call",
            function_id="fn-cross-task",
            kwargs={"litellm_session_id": "cross-task-session"},
        )
        assert trace_id_var.get() == log_obj.litellm_trace_id
        assert session_id_var.get() == "cross-task-session"

        async def restore_in_new_task():
            # Simulates async_success_handler running in a task spawned after
            # __init__ already ran elsewhere - a different Context object.
            log_obj._restore_correlation_context()
            return trace_id_var.get(), session_id_var.get()

        trace_in_child, session_in_child = await asyncio.create_task(restore_in_new_task())

        assert trace_in_child == "outer-trace-cross-task"
        assert session_in_child == "outer-session-cross-task"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


class TestNonInferenceCallTypesAreNotBilled:
    """A retrieved response replays the usage of the call that created it, so pricing a read
    of it double bills the same tokens. Regression tests for LIT-5602."""

    RETRIEVED_RESPONSE_USAGE = {"input_tokens": 4000, "output_tokens": 2000, "total_tokens": 6000}

    BACKGROUND_POLL_METADATA = {"internal_call_origin": "background_response_cost_poll"}

    def _logging_obj(self, call_type: str, litellm_metadata: dict | None = None):
        from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

        obj = LiteLLMLoggingObj(
            model="gpt-4o",
            messages=[],
            stream=False,
            call_type=call_type,
            start_time=time.time(),
            litellm_call_id=f"lit5602-{call_type}",
            function_id="fn-lit5602",
        )
        obj.update_environment_variables(
            model="gpt-4o",
            user="",
            optional_params={},
            litellm_params={
                "api_base": "",
                "custom_llm_provider": "openai",
                "litellm_metadata": litellm_metadata or {},
            },
        )
        return obj

    def _retrieved_response(self, background: bool | None = None):
        from litellm.types.llms.openai import ResponsesAPIResponse

        return ResponsesAPIResponse(
            id="resp_lit5602",
            created_at=1234567890,
            model="gpt-4o",
            output=[],
            usage=self.RETRIEVED_RESPONSE_USAGE,
            background=background,
        )

    def test_creating_a_response_is_still_priced(self):
        """Guards the tests below: the same response object must cost money on the create path."""
        cost = self._logging_obj("aresponses").response_cost_calculator(result=self._retrieved_response())
        assert cost is not None and cost > 0

    @pytest.mark.parametrize(
        "call_type",
        [
            "aget_responses",
            "adelete_responses",
            "acancel_responses",
            "alist_input_items",
            "avector_store_delete",
            "avector_store_file_content",
            "avector_store_file_delete",
        ],
    )
    def test_read_and_management_calls_cost_nothing(self, call_type):
        cost = self._logging_obj(call_type).response_cost_calculator(result=self._retrieved_response())
        assert cost == 0.0

    def test_retrieved_usage_is_not_re_reported_in_standard_logging_payload(self):
        from datetime import datetime

        from litellm.litellm_core_utils.litellm_logging import (
            get_standard_logging_object_payload,
        )

        logging_obj = self._logging_obj("aget_responses")
        now = datetime.now()
        payload = get_standard_logging_object_payload(
            kwargs={
                "litellm_call_id": "lit5602-payload",
                "model": "gpt-4o",
                "call_type": "aget_responses",
                "litellm_params": {},
            },
            init_response_obj=self._retrieved_response(),
            start_time=now,
            end_time=now,
            logging_obj=logging_obj,
            status="success",
        )

        assert payload is not None
        assert payload["prompt_tokens"] == 0
        assert payload["completion_tokens"] == 0
        assert payload["total_tokens"] == 0
        assert payload["response_cost"] == 0.0

    def test_background_cost_poll_read_is_still_priced(self):
        """A background create returns queued with no usage, so the poller's read carries the job's
        only billable usage. Zeroing it there means background jobs are never billed."""
        cost = self._logging_obj(
            "aget_responses", litellm_metadata=self.BACKGROUND_POLL_METADATA
        ).response_cost_calculator(result=self._retrieved_response())
        assert cost is not None and cost > 0

    def test_background_cost_poll_reports_usage_in_standard_logging_payload(self):
        from datetime import datetime

        from litellm.litellm_core_utils.litellm_logging import (
            get_standard_logging_object_payload,
        )

        now = datetime.now()
        payload = get_standard_logging_object_payload(
            kwargs={
                "litellm_call_id": "lit5602-poll-payload",
                "model": "gpt-4o",
                "call_type": "aget_responses",
                "litellm_params": {"litellm_metadata": self.BACKGROUND_POLL_METADATA},
            },
            init_response_obj=self._retrieved_response(),
            start_time=now,
            end_time=now,
            logging_obj=self._logging_obj("aget_responses", litellm_metadata=self.BACKGROUND_POLL_METADATA),
            status="success",
        )

        assert payload is not None
        assert payload["total_tokens"] == 6000

    def test_reading_a_background_response_is_still_priced(self):
        """A background create answers queued with no usage at all, so whoever reads the finished
        job is the first and only caller to see its tokens. Zeroing that read bills the job nothing."""
        cost = self._logging_obj("aget_responses").response_cost_calculator(
            result=self._retrieved_response(background=True)
        )
        assert cost is not None and cost > 0

    def test_reading_a_background_response_reports_usage_in_standard_logging_payload(self):
        from datetime import datetime

        from litellm.litellm_core_utils.litellm_logging import (
            get_standard_logging_object_payload,
        )

        now = datetime.now()
        payload = get_standard_logging_object_payload(
            kwargs={
                "litellm_call_id": "lit5602-background-payload",
                "model": "gpt-4o",
                "call_type": "aget_responses",
                "litellm_params": {},
            },
            init_response_obj=self._retrieved_response(background=True),
            start_time=now,
            end_time=now,
            logging_obj=self._logging_obj("aget_responses"),
            status="success",
        )

        assert payload is not None
        assert payload["total_tokens"] == 6000

    @pytest.mark.parametrize(
        "litellm_metadata",
        [
            {"_managed_background_response": True},
            {"internal_call_origin": "background_response_status_poll"},
        ],
        ids=["managed_read", "status_poll"],
    )
    def test_managed_read_of_a_background_response_is_free(self, litellm_metadata):
        """The proxy's cost poll bills a background response it tracks once, so a read the managed files
        hook marks, or the poll's own status check, must not bill the same tokens again."""
        logging_obj = self._logging_obj("aget_responses", litellm_metadata=litellm_metadata)
        cost = logging_obj.response_cost_calculator(result=self._retrieved_response(background=True))
        assert cost == 0.0

    def test_reading_a_foreground_response_is_still_free(self):
        """Guards the test above against a blanket exemption: an explicit background=false read was
        already billed by its create and must stay at zero."""
        cost = self._logging_obj("aget_responses").response_cost_calculator(
            result=self._retrieved_response(background=False)
        )
        assert cost == 0.0

    def _read_call_messages(self):
        logging_obj, _ = litellm.utils.function_setup(
            original_function="aget_responses",
            rules_obj=litellm.utils.Rules(),
            start_time=time.time(),
            **{"litellm_call_id": "lit5602-setup", "response_id": "resp_lit5602"},
        )
        return logging_obj.model_call_details["messages"]

    def test_read_calls_do_not_log_a_placeholder_chat_message(self):
        assert self._read_call_messages() == []

    def test_read_call_messages_survive_a_logger_that_walks_them(self):
        """Loggers reach into this value expecting a chat history and branch on it being a list.
        An empty list reads as no messages; a tuple matches no branch and crashes the success hook,
        and None is not iterable where other loggers walk it."""
        from litellm.integrations.lunary import parse_messages

        assert parse_messages(self._read_call_messages()) == []


def _build_success_payload(logging_obj, kwargs):
    import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    now = datetime.datetime.now()
    return get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )


def _guardrail_kwargs(response_cost):
    return {
        "litellm_call_id": "guardrail-cost-call",
        "model": "gpt-4o",
        "messages": [],
        "response_cost": response_cost,
        "litellm_params": {
            "metadata": {
                "standard_logging_guardrail_information": [
                    {
                        "guardrail_name": "bedrock-pre",
                        "guardrail_status": "success",
                        "guardrail_usage": {"topicPolicyUnits": 1, "contentPolicyUnits": 1},
                        "guardrail_cost": 0.0003,
                    },
                    {"guardrail_name": "no-usage-guardrail", "guardrail_status": "success"},
                ]
            }
        },
    }


def test_payload_response_cost_includes_guardrail_cost(logging_obj):
    """LIT-5651: provider-billed guardrail cost must count in response_cost."""
    payload = _build_success_payload(logging_obj, _guardrail_kwargs(response_cost=0.0000429))

    assert payload is not None
    assert payload["response_cost"] == pytest.approx(0.0003429)
    assert payload["cost_breakdown"] is not None
    assert payload["cost_breakdown"]["guardrail_cost"] == pytest.approx(0.0003)
    assert payload["cost_breakdown"]["total_cost"] == pytest.approx(0.0003)
    assert payload["hidden_params"]["response_cost"] == pytest.approx(0.0000429)


def test_payload_guardrail_cost_merges_into_existing_cost_breakdown(logging_obj):
    logging_obj.set_cost_breakdown(
        input_cost=0.00003,
        output_cost=0.0000129,
        total_cost=0.0000429,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
    )
    payload = _build_success_payload(logging_obj, _guardrail_kwargs(response_cost=0.0000429))

    assert payload is not None
    assert payload["response_cost"] == pytest.approx(0.0003429)
    assert payload["cost_breakdown"]["guardrail_cost"] == pytest.approx(0.0003)
    assert payload["cost_breakdown"]["total_cost"] == pytest.approx(0.0003429)
    assert payload["cost_breakdown"]["input_cost"] == pytest.approx(0.00003)
    assert logging_obj.cost_breakdown["total_cost"] == pytest.approx(0.0000429)


def test_cache_hit_payload_keeps_zero_components_beside_guardrail_cost(logging_obj):
    logging_obj.set_cost_breakdown(
        input_cost=0.00003,
        output_cost=0.0000129,
        total_cost=0.0000429,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
    )
    payload: Final = _build_success_payload(logging_obj, {**_guardrail_kwargs(response_cost=0.0), "cache_hit": True})

    assert payload is not None
    assert payload["response_cost"] == pytest.approx(0.0003)
    assert payload["cost_breakdown"] == {
        "input_cost": 0.0,
        "output_cost": 0.0,
        "tool_usage_cost": 0.0,
        "service_tier": None,
        "data_residency": None,
        "vertex_location": None,
        "guardrail_cost": pytest.approx(0.0003),
        "total_cost": pytest.approx(0.0003),
    }


def test_cache_hit_payload_keeps_the_served_pricing_basis_with_every_amount_at_zero(logging_obj):
    logging_obj.set_cost_breakdown(
        input_cost=0.00003,
        output_cost=0.0000129,
        total_cost=0.0000474,
        cost_for_built_in_tools_cost_usd_dollar=0.0000011,
        additional_costs={"azure_model_router_flat_cost": 0.00014},
        original_cost=0.00005,
        discount_percent=0.1,
        discount_amount=0.000005,
        margin_percent=0.05,
        margin_fixed_amount=0.000001,
        margin_total_amount=0.0000035,
        cache_read_cost=0.000002,
        cache_creation_cost=0.000003,
        reasoning_cost=0.000004,
        service_tier="priority",
        data_residency="eu",
        vertex_location="europe-west4",
    )
    kwargs: Final = {"litellm_call_id": "hit-basis-call", "model": "gpt-4o", "messages": [], "cache_hit": True}

    payload: Final = _build_success_payload(logging_obj, kwargs)

    assert payload is not None
    assert payload["cost_breakdown"] == {
        "input_cost": 0.0,
        "output_cost": 0.0,
        "total_cost": 0.0,
        "tool_usage_cost": 0.0,
        "additional_costs": {"azure_model_router_flat_cost": 0.0},
        "original_cost": 0.0,
        "discount_percent": 0.1,
        "discount_amount": 0.0,
        "margin_percent": 0.05,
        "margin_fixed_amount": 0.0,
        "margin_total_amount": 0.0,
        "cache_read_cost": 0.0,
        "cache_creation_cost": 0.0,
        "reasoning_cost": 0.0,
        "service_tier": "priority",
        "data_residency": "eu",
        "vertex_location": "europe-west4",
    }


def test_payload_without_guardrail_cost_is_unchanged(logging_obj):
    kwargs = {
        "litellm_call_id": "no-guardrail-call",
        "model": "gpt-4o",
        "messages": [],
        "response_cost": 0.0000429,
        "litellm_params": {"metadata": {}},
    }
    payload = _build_success_payload(logging_obj, kwargs)

    assert payload is not None
    assert payload["response_cost"] == pytest.approx(0.0000429)
    assert payload["cost_breakdown"] is None


_AWS_SECRET = "wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY"
_GEMINI_KEY = "AIzaSyC0000000000000000000000000000000"


def test_empty_api_base_does_not_dump_call_state(logging_obj):
    """Direct (non-HTTP) providers pass api_base='', which used to echo model_call_details."""
    logging_obj.model_call_details["litellm_params"] = {
        "api_key": "sk-proj-hunter2hunter2hunter2hunter2",
        "aws_secret_access_key": _AWS_SECRET,
    }

    curl_command = logging_obj._get_request_curl_command(
        api_base="",
        headers={},
        additional_args={},
        data={"model": "some-model"},
    )

    assert "litellm_call_id" not in curl_command
    assert _AWS_SECRET not in curl_command
    assert "hunter2" not in curl_command


def test_pre_call_redacts_and_masks_raw_request(logging_obj):
    """log_raw_request_response echoes the request body and api_base back to loggers/UI."""
    metadata = {"user_api_key_alias": "qa-key"}
    logging_obj.model_call_details["litellm_params"] = {"metadata": metadata}
    logging_obj.log_raw_request_response = True

    logging_obj.pre_call(
        input="hi",
        api_key="",
        additional_args={
            "api_base": f"https://generativelanguage.googleapis.com/v1beta/models/x:generateContent?key={_GEMINI_KEY}",
            "headers": {},
            "complete_input_dict": {"aws_secret_access_key": _AWS_SECRET},
        },
    )

    raw_request = metadata["raw_request"]
    assert _AWS_SECRET not in raw_request
    assert "REDACTED" in raw_request

    raw_api_base = logging_obj.model_call_details["raw_request_typed_dict"]["raw_request_api_base"]
    assert _GEMINI_KEY not in raw_api_base
    assert "key=*****" in raw_api_base


def test_pre_call_masks_the_vertex_labels_header_in_logs_but_not_on_the_wire(logging_obj):
    labels: Final = base64.b64encode(json.dumps({"user": "jane@example.com"}).encode()).decode()
    outbound_headers: Final = {"X-Vertex-AI-Labels": labels, "anthropic-version": "vertex-2023-10-16"}
    metadata: Final = {"user_api_key_alias": "qa-key"}
    logging_obj.model_call_details["litellm_params"] = {"metadata": metadata}
    logging_obj.log_raw_request_response = True

    logging_obj.pre_call(
        input="hi",
        api_key="",
        additional_args={
            "api_base": "https://us-east5-aiplatform.googleapis.com/v1/claude:rawPredict",
            "headers": outbound_headers,
            "complete_input_dict": {},
        },
    )

    assert logging_obj.model_call_details["raw_request_typed_dict"]["raw_request_headers"] == {
        "X-Vertex-AI-Labels": REDACTED_HEADER_VALUE,
        "anthropic-version": "vertex-2023-10-16",
    }
    assert labels not in metadata["raw_request"]
    assert outbound_headers["X-Vertex-AI-Labels"] == labels


_PRIVATE_RAW_REQUEST_ARGS: Final = {
    "api_base": "https://api.openai.com/v1/chat/completions",
    "headers": {},
    "complete_input_dict": {"messages": [{"role": "user", "content": "PRIVATE-PHRASE"}]},
}


def _pre_call_with_raw_request_logging(logging_obj) -> dict:
    metadata: Final = {"user_api_key_alias": "qa-key"}
    logging_obj.model_call_details["litellm_params"] = {"metadata": metadata}
    logging_obj.log_raw_request_response = True
    logging_obj.pre_call(input="hi", api_key="", additional_args=_PRIVATE_RAW_REQUEST_ARGS)
    return metadata


def _assert_raw_request_redacted_for_callbacks_only(logging_obj, metadata: dict) -> None:
    assert metadata["raw_request"] == REDACTED_BY_LITELLM
    typed_dict: Final = logging_obj.model_call_details["raw_request_typed_dict"]
    assert typed_dict["raw_request_body"] == _PRIVATE_RAW_REQUEST_ARGS["complete_input_dict"]
    assert typed_dict["error"] is None


@pytest.mark.parametrize("strip", [True, False])
def test_pre_call_raw_request_is_redacted_for_callbacks_only_under_strip_base64_files_from_logs(
    logging_obj: Logging, monkeypatch: pytest.MonkeyPatch, strip: bool
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)

    metadata: Final = _pre_call_with_raw_request_logging(logging_obj)

    if strip:
        _assert_raw_request_redacted_for_callbacks_only(logging_obj, metadata)
    else:
        assert "PRIVATE-PHRASE" in metadata["raw_request"]


def test_pre_call_raw_request_honors_turn_off_message_logging_set_after_import(logging_obj, monkeypatch):
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)

    metadata = _pre_call_with_raw_request_logging(logging_obj)

    _assert_raw_request_redacted_for_callbacks_only(logging_obj, metadata)


def test_pre_call_raw_request_honors_per_request_turn_off_message_logging(logging_obj, monkeypatch):
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    logging_obj.model_call_details["standard_callback_dynamic_params"] = {"turn_off_message_logging": True}

    metadata = _pre_call_with_raw_request_logging(logging_obj)

    _assert_raw_request_redacted_for_callbacks_only(logging_obj, metadata)


def test_debugging_log_honors_json_logs_set_after_import(logging_obj, monkeypatch):
    monkeypatch.setattr(litellm, "json_logs", True)
    logging_obj.litellm_request_debug = True

    with patch("litellm.litellm_core_utils.litellm_logging.verbose_logger.warning") as warning:
        logging_obj._print_llm_call_debugging_log(api_base="https://api.openai.com/v1", headers={}, additional_args={})

    assert "https://api.openai.com/v1" in warning.call_args.kwargs["extra"]["api_base"]


def test_debugging_log_with_json_logs_tolerates_missing_headers(logging_obj, monkeypatch):
    monkeypatch.setattr(litellm, "json_logs", True)
    logging_obj.litellm_request_debug = True

    with patch("litellm.litellm_core_utils.litellm_logging.verbose_logger.warning") as warning:
        logging_obj._print_llm_call_debugging_log(
            api_base="https://api.openai.com/v1", headers=None, additional_args={}
        )

    assert "https://api.openai.com/v1" in warning.call_args.kwargs["extra"]["api_base"]


def _streaming_logging_obj_with_callbacks(callbacks: list[CustomLogger]):
    import datetime

    obj = LitellmLogging(
        model="anthropic/claude-opus-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=datetime.datetime.now(),
        litellm_call_id="slot-leak-test",
        function_id="slot-leak-test",
    )
    obj.model_call_details["litellm_params"] = {"metadata": {}}
    return patch.object(obj, "get_combined_callback_list", return_value=callbacks), obj


def _assembled_stream_result():
    response = ModelResponse()
    response.choices[0].message.content = "hello"
    return response


@pytest.mark.asyncio
async def test_streaming_success_callbacks_survive_logging_hook_failure():
    """Regression for leaked max_parallel_requests slots: a raising
    async_logging_hook must not abort the success-callback loop that
    releases the rate-limiter slot."""
    broken = CustomLogger()
    broken.async_logging_hook = AsyncMock(side_effect=RuntimeError("broken stream payload"))
    releasing = CustomLogger()
    releasing.async_log_success_event = AsyncMock()

    patcher, logging_obj = _streaming_logging_obj_with_callbacks([broken, releasing])
    with patcher:
        await logging_obj.async_success_handler(result=_assembled_stream_result())

    releasing.async_log_success_event.assert_awaited_once()


@pytest.mark.asyncio
async def test_streaming_success_callbacks_survive_cost_calculation_failure():
    releasing = CustomLogger()
    releasing.async_log_success_event = AsyncMock()

    patcher, logging_obj = _streaming_logging_obj_with_callbacks([releasing])
    with patcher, patch.object(logging_obj, "response_cost_calculator", side_effect=ValueError("bad usage block")):
        await logging_obj.async_success_handler(result=_assembled_stream_result())

    assert logging_obj.model_call_details["response_cost"] is None
    releasing.async_log_success_event.assert_awaited_once()


@pytest.mark.asyncio
async def test_streaming_success_callbacks_survive_standard_logging_payload_failure():
    releasing = CustomLogger()
    releasing.async_log_success_event = AsyncMock()

    patcher, logging_obj = _streaming_logging_obj_with_callbacks([releasing])
    with (
        patcher,
        patch.object(logging_obj, "_build_standard_logging_payload", side_effect=ValueError("incomplete stream")),
    ):
        await logging_obj.async_success_handler(result=_assembled_stream_result())

    assert logging_obj.model_call_details.get("standard_logging_object") is None
    releasing.async_log_success_event.assert_awaited_once()


@pytest.mark.asyncio
async def test_streaming_success_callbacks_survive_guardrail_logging_hook_failure():
    from litellm.integrations.custom_guardrail import CustomGuardrail

    skipping = CustomGuardrail(guardrail_name="skipping-guardrail")
    skipping.should_run_guardrail = MagicMock(return_value=False)
    skipping.async_logging_hook = AsyncMock()
    raising = CustomGuardrail(guardrail_name="raising-guardrail")
    raising.should_run_guardrail = MagicMock(return_value=True)
    raising.async_logging_hook = AsyncMock(side_effect=RuntimeError("guardrail hook failed"))
    releasing = CustomLogger()
    releasing.async_log_success_event = AsyncMock()

    patcher, logging_obj = _streaming_logging_obj_with_callbacks([skipping, raising, releasing])
    with patcher:
        await logging_obj.async_success_handler(result=_assembled_stream_result())

    skipping.async_logging_hook.assert_not_awaited()
    raising.async_logging_hook.assert_awaited_once()
    releasing.async_log_success_event.assert_awaited_once()


def _async_request_logging_obj(call_id: str, callbacks: list[CustomLogger], stream: bool = False) -> LitellmLogging:
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type="acompletion",
        start_time=datetime.datetime.now(),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=callbacks,
    )
    logging_obj.update_environment_variables(litellm_params={"acompletion": True, "metadata": {}}, optional_params={})
    return logging_obj


@pytest.mark.parametrize(("success_callbacks", "expected"), [(["cache"], False), (["cache", "athina"], True)])
def test_cache_callback_alone_does_not_start_sync_callbacks_for_async_requests(
    monkeypatch: pytest.MonkeyPatch, success_callbacks: list[str], expected: bool
) -> None:
    monkeypatch.setattr(litellm, "success_callback", success_callbacks)
    logging_obj: Final = _async_request_logging_obj("cache-gate", [])

    assert logging_obj._should_run_sync_callbacks_for_async_calls() is expected


class _FailureHookRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.hooks: list[str] = []

    def log_failure_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        self.hooks.append("sync_failure")


class _BothFailureHooksRecorder(_FailureHookRecorder):
    async def async_log_failure_event(
        self, kwargs: object, response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.hooks.append("async_failure")


def _failure_hook_count_logging_obj(
    call_type: str, recorder: _FailureHookRecorder, *, async_failure_listed: bool
) -> LitellmLogging:
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini-tts",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type=call_type,
        start_time=datetime.datetime.now(),
        litellm_call_id=f"failure-hook-count-{call_type}",
        function_id=f"failure-hook-count-{call_type}",
        dynamic_failure_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder] if async_failure_listed else [],
    )
    logging_obj.update_environment_variables(litellm_params={"metadata": {}}, optional_params={})
    return logging_obj


@pytest.fixture
def no_global_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        monkeypatch.setattr(litellm, name, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("recorder_type", "async_listed", "expected"),
    [
        (_BothFailureHooksRecorder, True, ["async_failure"]),
        (_FailureHookRecorder, True, ["sync_failure"]),
        (_BothFailureHooksRecorder, False, ["sync_failure"]),
    ],
)
@pytest.mark.parametrize("call_type", ["aspeech", "atranscription", "aimage_edit", "asearch"])
@pytest.mark.usefixtures("no_global_callbacks")
async def test_async_call_outside_the_async_flag_list_gets_one_custom_logger_failure_hook(
    call_type: str, recorder_type: type[_FailureHookRecorder], async_listed: bool, expected: list[str]
) -> None:
    recorder: Final = recorder_type()
    logging_obj: Final = _failure_hook_count_logging_obj(call_type, recorder, async_failure_listed=async_listed)

    logging_obj.failure_handler(ValueError("upstream rejected"), "traceback", for_async_request=True)
    await logging_obj.async_failure_handler(ValueError("upstream rejected"), "traceback")

    assert recorder.hooks == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_global_callbacks")
async def test_logger_in_the_global_failure_callback_lists_gets_one_failure_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder: Final = _BothFailureHooksRecorder()
    monkeypatch.setattr(litellm, "failure_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini-tts",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="aspeech",
        start_time=datetime.datetime.now(),
        litellm_call_id="global-failure",
        function_id="global-failure",
    )
    logging_obj.update_environment_variables(litellm_params={"metadata": {}}, optional_params={})

    logging_obj.failure_handler(ValueError("upstream rejected"), "traceback", for_async_request=True)
    await logging_obj.async_failure_handler(ValueError("upstream rejected"), "traceback")

    assert recorder.hooks == ["async_failure"]


@pytest.mark.usefixtures("no_global_callbacks")
def test_failure_handler_run_without_an_async_failure_run_keeps_the_sync_hook() -> None:
    recorder: Final = _BothFailureHooksRecorder()

    _failure_hook_count_logging_obj("aspeech", recorder, async_failure_listed=True).failure_handler(
        ValueError("upstream rejected"), "traceback"
    )

    assert recorder.hooks == ["sync_failure"]


@pytest.mark.usefixtures("no_global_callbacks")
def test_async_call_outside_the_async_flag_list_still_runs_sync_failure_function_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm_logging, "customLogger", CustomLogger())
    calls: Final[list[str]] = []

    def failure_function(kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        calls.append("function_failure")

    recorder: Final = _BothFailureHooksRecorder()
    logging_obj: Final = _failure_hook_count_logging_obj("aspeech", recorder, async_failure_listed=True)
    logging_obj.dynamic_failure_callbacks = [recorder, failure_function]

    logging_obj.failure_handler(ValueError("upstream rejected"), "traceback", for_async_request=True)

    assert calls == ["function_failure"]
    assert recorder.hooks == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_global_callbacks")
async def test_client_wrapped_failure_gives_a_logger_in_litellm_callbacks_one_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder: Final = _BothFailureHooksRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    @litellm.utils.client
    async def aspeech(model: str, input: str, voice: str, **kwargs: object) -> None:
        raise litellm.BadRequestError(message="upstream rejected", model=model, llm_provider="openai")

    @litellm.utils.client
    def speech(model: str, input: str, voice: str, **kwargs: object) -> None:
        raise litellm.BadRequestError(message="upstream rejected", model=model, llm_provider="openai")

    with pytest.raises(litellm.BadRequestError):
        await aspeech(model="gpt-4o-mini-tts", input="hi", voice="alloy")
    with pytest.raises(litellm.BadRequestError):
        speech(model="gpt-4o-mini-tts", input="hi", voice="alloy")

    assert recorder.hooks == ["async_failure", "sync_failure"]


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_off_message_logging", [False, True])
@pytest.mark.parametrize("make_response", [ModelResponse, _responses_api_response_with_text])
async def test_sync_success_handler_landing_after_logging_hook_keeps_hook_payload_edits(
    monkeypatch: pytest.MonkeyPatch, make_response: Callable[[], object], turn_off_message_logging: bool
) -> None:
    mirrored: Final = {"x-ratelimit-model_per_project-limit-requests": 600}
    response: Final = make_response()
    seen_edits: Final[list[tuple[object, object]]] = []

    class MirroringHook(CustomLogger):
        async def async_logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            payload = kwargs["standard_logging_object"]
            assert isinstance(payload, dict)
            payload["hidden_params"]["additional_headers"] = dict(mirrored)
            payload["response"] = "masked by hook"
            logging_obj.success_handler(result=response, for_async_request=True)
            return kwargs, result

    class Recorder(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            payload = kwargs["standard_logging_object"]
            assert isinstance(payload, dict)
            seen_edits.append((payload["hidden_params"]["additional_headers"], payload["response"]))

    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "turn_off_message_logging", turn_off_message_logging)
    logging_obj: Final = _async_request_logging_obj("late-sync-rebuild", [MirroringHook(), Recorder()])

    await logging_obj.async_success_handler(result=response)

    assert seen_edits == [(mirrored, "masked by hook")]


class _ResponseEditingHook(CustomLogger):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        payload = kwargs["standard_logging_object"]
        assert isinstance(payload, dict)
        payload["response"] = "edited by sync hook"
        return kwargs, result


def test_sync_logging_hook_edits_stay_off_a_caller_supplied_payload_for_async_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync_payloads: Final[list[object]] = []

    class AthinaRecorder:
        def log_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: object,
            end_time: object,
            print_verbose: object,
        ) -> None:
            sync_payloads.append(kwargs["standard_logging_object"])

    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [_ResponseEditingHook(), "athina"])
    monkeypatch.setattr(litellm_logging, "athinaLogger", AthinaRecorder())
    logging_obj: Final = _async_request_logging_obj("caller-supplied-payload", [])
    supplied_payload: Final = {"id": "caller-supplied-payload", "response": "original"}
    logging_obj.model_call_details["standard_logging_object"] = supplied_payload

    logging_obj.success_handler(
        result=ModelResponse(), for_async_request=True, standard_logging_object=supplied_payload
    )

    assert len(sync_payloads) == 1
    sync_payload: Final = sync_payloads[0]
    assert isinstance(sync_payload, dict)
    assert sync_payload["response"] == "edited by sync hook"
    assert supplied_payload == {"id": "caller-supplied-payload", "response": "original"}
    assert logging_obj.model_call_details["standard_logging_object"] is supplied_payload


@pytest.mark.asyncio
async def test_sync_only_logger_keeps_the_async_payload_when_its_result_builds_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync_payloads: Final[list[object]] = []
    sync_logged: Final = threading.Event()

    class AthinaRecorder:
        def log_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: object,
            end_time: object,
            print_verbose: object,
        ) -> None:
            sync_payloads.append(kwargs.get("standard_logging_object"))
            sync_logged.set()

    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [_ResponseEditingHook(), "athina"])
    monkeypatch.setattr(litellm_logging, "athinaLogger", AthinaRecorder())
    logging_obj: Final = LitellmLogging(
        model="pass-through-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.datetime.now(),
        litellm_call_id="pass-through-sync-logger",
        function_id="pass-through-sync-logger",
    )
    logging_obj.update_environment_variables(litellm_params={"metadata": {}}, optional_params={})
    raw_body: Final = json.dumps({"answer": "plain text"})
    await logging_obj.async_success_handler(result=raw_body)
    async_payload: Final = logging_obj.model_call_details.get("standard_logging_object")
    assert isinstance(async_payload, dict)
    async_payload_before_sync: Final = dict(async_payload)
    assert sync_logged.wait(timeout=10)

    assert sync_payloads == [{**async_payload_before_sync, "response": "edited by sync hook"}]
    assert logging_obj.model_call_details["standard_logging_object"] is async_payload
    assert async_payload == async_payload_before_sync


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("entrypoint", ["handle_sync_success_callbacks_for_async_calls", "dispatch_success_handlers"])
@pytest.mark.parametrize(
    ("callback_name", "logger_global"),
    [
        ("athina", "athinaLogger"),
        ("promptlayer", "promptLayerLogger"),
        ("wandb", "weightsBiasesLogger"),
        ("lunary", "lunaryLogger"),
        ("helicone", "heliconeLogger"),
        ("greenscale", "greenscaleLogger"),
        ("s3", "s3Logger"),
        ("traceloop", "traceloopLogger"),
    ],
)
async def test_sync_only_logger_gets_its_own_payload_for_async_requests(
    monkeypatch: pytest.MonkeyPatch, stream: bool, entrypoint: str, callback_name: str, logger_global: str
) -> None:
    sync_logged: Final = threading.Event()
    sync_payloads: Final[list[object]] = []
    async_payloads: Final[list[object]] = []

    class LegacyLoggerRecorder:
        def _record(self, **call: object) -> None:
            kwargs = call["kwargs"]
            assert isinstance(kwargs, dict)
            sync_payloads.append(kwargs["standard_logging_object"])
            sync_logged.set()

        log_event = log_success = _record

    class AsyncRecorder(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            async_payloads.append(kwargs["standard_logging_object"])

    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [callback_name])
    monkeypatch.setattr(litellm_logging, logger_global, LegacyLoggerRecorder(), raising=False)
    response: Final = ModelResponse(id="chatcmpl-sync-only")
    logging_obj: Final = _async_request_logging_obj("sync-only-logger", [AsyncRecorder()], stream=stream)
    now: Final = datetime.datetime.now()

    if entrypoint == "dispatch_success_handlers":
        await logging_obj.dispatch_success_handlers(result=response, start_time=now, end_time=now)
    else:
        await logging_obj.async_success_handler(result=response, start_time=now, end_time=now)
        logging_obj.handle_sync_success_callbacks_for_async_calls(result=response, start_time=now, end_time=now)

    assert sync_logged.wait(timeout=10)
    assert len(async_payloads) == 1
    assert len(sync_payloads) == 1
    async_payload: Final = async_payloads[0]
    sync_payload: Final = sync_payloads[0]
    assert isinstance(async_payload, dict)
    assert isinstance(sync_payload, dict)
    assert sync_payload["id"] == async_payload["id"]
    assert sync_payload is not async_payload
    assert logging_obj.model_call_details["standard_logging_object"] is async_payload


def _resolve(custom_llm_provider, litellm_params, optional_params, model):
    from litellm.litellm_core_utils.litellm_logging import (
        resolve_vertex_location_for_cost,
    )

    return resolve_vertex_location_for_cost(
        custom_llm_provider=custom_llm_provider,
        litellm_params=litellm_params,
        optional_params=optional_params,
        model=model,
    )


def test_resolve_vertex_location_for_cost():
    """Vertex requests resolve the serving location the way dispatch does; other providers get None."""
    assert _resolve("openai", {"vertex_location": "us-east5"}, None, "gpt-4o") is None
    assert _resolve(None, {}, None, "gemini-3.5-flash") is None
    assert _resolve("vertex_ai", {"vertex_location": "us-east5"}, None, "gemini-3.5-flash") == "us-east5"
    assert _resolve("vertex_ai", {"vertex_location": "global"}, None, "gemini-3.5-flash") == "global"
    assert (
        _resolve("vertex_ai_beta", {"vertex_ai_location": "europe-west1"}, None, "claude-haiku-4-5@20251001")
        == "europe-west1"
    )


def test_resolve_vertex_location_for_cost_reads_optional_params(monkeypatch):
    """
    On the proxy the logging object predates deployment selection, so the deployment's
    configured location only reaches it through optional_params. A configured global
    location must beat the environment fallback, or every proxy call gets the regional uplift.
    """
    monkeypatch.setenv("VERTEXAI_LOCATION", "us-east5")
    monkeypatch.setattr(litellm, "vertex_location", None)

    assert _resolve("vertex_ai", {}, {"vertex_location": "global"}, "gemini-3.5-flash") == "global"
    assert _resolve("vertex_ai", None, {"vertex_location": "europe-west1"}, "gemini-3.5-flash") == "europe-west1"
    assert (
        _resolve(
            "vertex_ai",
            {"vertex_location": "us-east5"},
            {"vertex_location": "global"},
            "gemini-3.5-flash",
        )
        == "global"
    )
    assert _resolve("vertex_ai", {"vertex_location": "global"}, {}, "gemini-3.5-flash") == "global"
    assert _resolve("vertex_ai", {}, {}, "gemini-3.5-flash") == "us-east5"


def test_resolve_vertex_location_for_cost_default_region(monkeypatch):
    """With no location configured anywhere, resolution lands on the dispatch default us-central1."""
    monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    monkeypatch.setattr(litellm, "vertex_location", None)

    assert _resolve("vertex_ai", {}, None, "gemini-3.5-flash") == "us-central1"
    assert _resolve("vertex_ai", None, None, "gemini-3.5-flash") == "us-central1"


def test_resolve_vertex_location_for_cost_without_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A retrieve of a raw Vertex batch id carries no model, and still prices in its configured location."""
    monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    monkeypatch.setattr(litellm, "vertex_location", None)

    assert _resolve("vertex_ai", {"vertex_location": "europe-west1"}, None, None) == "europe-west1"
    assert _resolve("vertex_ai", {}, None, None) == _resolve("vertex_ai", {}, None, "a-model-missing-from-the-cost-map")


def test_resolve_mantle_region_for_cost(monkeypatch):
    """Bedrock Mantle requests resolve the served region the way dispatch does (explicit
    aws_region_name, then the api_base host, then the default); other providers get None."""
    from litellm.litellm_core_utils.litellm_logging import resolve_mantle_region_for_cost

    for var in ("BEDROCK_MANTLE_REGION", "BEDROCK_MANTLE_API_BASE", "AWS_REGION_NAME", "AWS_REGION"):
        monkeypatch.delenv(var, raising=False)

    assert resolve_mantle_region_for_cost("bedrock", {"aws_region_name": "us-gov-west-1"}) is None
    assert resolve_mantle_region_for_cost(None, {"aws_region_name": "us-gov-west-1"}) is None
    assert resolve_mantle_region_for_cost("bedrock_mantle", {"aws_region_name": "us-gov-west-1"}) == "us-gov-west-1"
    assert (
        resolve_mantle_region_for_cost(
            "bedrock_mantle",
            {"api_base": "https://bedrock-mantle.us-gov-west-1.api.aws/openai/v1/chat/completions"},
        )
        == "us-gov-west-1"
    )
    assert resolve_mantle_region_for_cost("bedrock_mantle", None) == "us-east-1"


@pytest.mark.parametrize(
    ("model", "region", "pricing_key"),
    [
        (
            "bedrock/mantle/anthropic.claude-sonnet-5-5",
            "us-gov-west-1",
            "bedrock_mantle/us-gov-west-1/anthropic.claude-sonnet-5-5",
        ),
        (
            "bedrock/mantle/anthropic.claude-sonnet-5-5",
            "us-west-2",
            "anthropic.claude-sonnet-5-5",
        ),
        (
            "bedrock_mantle/anthropic.claude-sonnet-5-5",
            "us-gov-west-1",
            "bedrock_mantle/us-gov-west-1/anthropic.claude-sonnet-5-5",
        ),
        (
            "bedrock/mantle/anthropic.claude-sonnet-5-5",
            None,
            "bedrock_mantle/us-gov-west-1/anthropic.claude-sonnet-5-5",
        ),
    ],
)
def test_mantle_response_cost_uses_served_region(
    model: str, region: str | None, pricing_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "us-gov-west-1")

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "msg_region_cost",
                "type": "message",
                "role": "assistant",
                "model": "anthropic.claude-sonnet-5-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1000000, "output_tokens": 1000000},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        response: Final = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            aws_region_name=region,
            aws_access_key_id="test",
            aws_secret_access_key="test",
            client=HTTPHandler(client=client),
        )

    row: Final = litellm.model_cost[pricing_key]
    expected_cost: Final[float] = 1000000 * (row["input_cost_per_token"] + row["output_cost_per_token"])
    assert response._hidden_params["response_cost"] == pytest.approx(expected_cost)


def test_response_cost_calculator_prices_mantle_calls_on_the_served_region(monkeypatch):
    """
    Mantle responses carry no region of their own (the OpenAI-compatible transform rebuilds the
    response, and streams never had one), so the logging layer must price them from the region
    the deployment was served in: an explicit aws_region_name or the api_base host, both of which
    must select the GovCloud row over the commercial one.
    """
    from datetime import datetime

    from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", get_model_cost_map(url=""))
    for var in ("BEDROCK_MANTLE_REGION", "BEDROCK_MANTLE_API_BASE", "AWS_REGION_NAME", "AWS_REGION"):
        monkeypatch.delenv(var, raising=False)

    def cost_with(litellm_params):
        logging_obj = LitellmLogging(
            model="xai.grok-4.3",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="completion",
            start_time=datetime.now(),
            litellm_call_id="mantle-region",
            function_id="f",
        )
        logging_obj.update_environment_variables(
            model="xai.grok-4.3",
            user="",
            optional_params={},
            litellm_params=litellm_params,
            custom_llm_provider="bedrock_mantle",
        )
        response = ModelResponse(
            id="resp-1",
            model="xai.grok-4.3",
            choices=[{"message": {"role": "assistant", "content": "hello"}, "index": 0, "finish_reason": "stop"}],
            usage={"prompt_tokens": 38, "completion_tokens": 20, "total_tokens": 58},
        )
        return logging_obj.response_cost_calculator(result=response)

    commercial = litellm.model_cost["bedrock_mantle/xai.grok-4.3"]
    gov = litellm.model_cost["bedrock_mantle/us-gov-west-1/xai.grok-4.3"]
    expected_commercial = 38 * commercial["input_cost_per_token"] + 20 * commercial["output_cost_per_token"]
    expected_gov = 38 * gov["input_cost_per_token"] + 20 * gov["output_cost_per_token"]
    assert expected_gov != expected_commercial

    assert cost_with({"api_base": ""}) == pytest.approx(expected_commercial)
    assert cost_with({"aws_region_name": "us-gov-west-1"}) == pytest.approx(expected_gov)
    assert cost_with(
        {"api_base": "https://bedrock-mantle.us-gov-west-1.api.aws/openai/v1/chat/completions"}
    ) == pytest.approx(expected_gov)


def test_response_cost_calculator_prices_proxy_vertex_calls_on_the_configured_location(monkeypatch):
    """
    Proxy-shaped logging objects (created before the router picks a deployment) carry the
    deployment's vertex_location only in optional_params. A global deployment must price at
    base rates even when the environment points at a regional location, and a regional one
    must price with the uplift.
    """
    from datetime import datetime

    from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", get_model_cost_map(url=""))
    monkeypatch.setenv("VERTEXAI_LOCATION", "us-east5")
    monkeypatch.setattr(litellm, "vertex_location", None)

    def cost_at(location):
        logging_obj = LitellmLogging(
            model="gemini-3.5-flash",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="completion",
            start_time=datetime.now(),
            litellm_call_id=f"vertex-loc-{location}",
            function_id="f",
        )
        logging_obj.update_environment_variables(
            model="gemini-3.5-flash",
            user="",
            optional_params={"vertex_location": location},
            litellm_params={"api_base": ""},
            custom_llm_provider="vertex_ai",
        )
        response = ModelResponse(
            id="resp-1",
            model="gemini-3.5-flash",
            choices=[{"message": {"role": "assistant", "content": "hello"}, "index": 0, "finish_reason": "stop"}],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )
        return logging_obj.response_cost_calculator(result=response)

    info = litellm.model_cost["vertex_ai/gemini-3.5-flash"]
    expected_global = 10 * info["input_cost_per_token"] + 5 * info["output_cost_per_token"]

    assert cost_at("global") == pytest.approx(expected_global)
    assert cost_at("us-east5") == pytest.approx(info["regional_endpoint_uplift_multiplier"] * expected_global)


def test_response_cost_calculator_prices_proxy_vertex_image_calls_on_the_configured_location(monkeypatch):
    from datetime import datetime

    from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map
    from litellm.types.utils import ImageObject, ImageUsage, ImageUsageInputTokensDetails

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **get_model_cost_map(url=""),
            "vertex_ai/fake-regional-image-model": {
                "litellm_provider": "vertex_ai-language-models",
                "mode": "image_generation",
                "input_cost_per_token": 5e-07,
                "output_cost_per_image_token": 6e-05,
                "regional_endpoint_uplift_multiplier": 1.1,
            },
        },
    )
    monkeypatch.setenv("VERTEXAI_LOCATION", "us-east5")
    monkeypatch.setattr(litellm, "vertex_location", None)

    def cost_at(location):
        logging_obj = LitellmLogging(
            model="fake-regional-image-model",
            messages=[],
            stream=False,
            call_type="image_generation",
            start_time=datetime.now(),
            litellm_call_id=f"vertex-image-loc-{location}",
            function_id="f",
        )
        logging_obj.update_environment_variables(
            model="fake-regional-image-model",
            user="",
            optional_params={"vertex_location": location},
            litellm_params={"api_base": ""},
            custom_llm_provider="vertex_ai",
        )
        response = ImageResponse(
            data=[ImageObject(b64_json="img")],
            usage=ImageUsage(
                input_tokens=100,
                input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=100),
                output_tokens=1120,
                total_tokens=1220,
            ),
        )
        return logging_obj.response_cost_calculator(result=response)

    expected_global = 100 * 5e-07 + 1120 * 6e-05

    assert cost_at("global") == pytest.approx(expected_global)
    assert cost_at("us-east5") == pytest.approx(1.1 * expected_global)


def test_set_cost_breakdown_stores_vertex_location():
    """vertex_location is recorded in the pricing basis, None for non-vertex requests."""
    from datetime import datetime

    logging_obj = LitellmLogging(
        model="vertex_ai/claude-haiku-4-5@20251001",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime.now(),
        litellm_call_id="vertex-location-set",
        function_id="f",
    )
    logging_obj.set_cost_breakdown(
        input_cost=0.001,
        output_cost=0.002,
        total_cost=0.003,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
        vertex_location="us-east5",
    )
    assert logging_obj.cost_breakdown["vertex_location"] == "us-east5"

    no_location = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime.now(),
        litellm_call_id="vertex-location-absent",
        function_id="f",
    )
    no_location.set_cost_breakdown(
        input_cost=0.001,
        output_cost=0.002,
        total_cost=0.003,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
    )
    assert no_location.cost_breakdown.get("vertex_location") is None


def test_prompt_hooks_run_without_a_prompt_id_only_for_a_model_behind_the_agent_routing_prefix(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "vector_store_registry", None)

    assert logging_obj.should_run_prompt_management_hooks(non_default_params={"model": "litellm_agent/openai/gpt"})
    assert not logging_obj.should_run_prompt_management_hooks(non_default_params={"model": "openai/gpt"})


def test_prompt_hooks_skip_prompt_managers_when_no_prompt_id(logging_obj, tmp_path, monkeypatch):
    """
    Regression for UI-injected `vector_store_ids: []` and always-on non-empty `vector_store_ids`
    with a registered prompt manager (e.g. dotprompt): requests without a prompt_id 500'd with
    "prompt_id is required for Prompt Management Base class" instead of completing normally.
    """
    from litellm.integrations.arize.arize_phoenix_prompt_manager import ArizePhoenixPromptManager
    from litellm.integrations.dotprompt.dotprompt_manager import DotpromptManager
    from litellm.integrations.vector_store_integrations.base_vector_store import BaseVectorStore
    from litellm.integrations.vector_store_integrations.vector_store_pre_call_hook import (
        VectorStorePreCallHook,
    )
    from litellm.types.vector_stores import LiteLLM_ManagedVectorStore
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

    (tmp_path / "stem.prompt").write_text("---\nmodel: gemini-2.5-flash\n---\nyou are a stem tutor\n")
    dotprompt_manager = DotpromptManager(prompt_directory=str(tmp_path))
    arize_manager = ArizePhoenixPromptManager(api_key="fake-key", api_base="http://127.0.0.1:9")
    litellm.logging_callback_manager.add_litellm_callback(dotprompt_manager)
    litellm.logging_callback_manager.add_litellm_callback(arize_manager)
    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            vector_stores=[LiteLLM_ManagedVectorStore(vector_store_id="vs_123", custom_llm_provider="openai")]
        ),
    )

    messages = [{"role": "user", "content": "hi"}]
    try:
        assert not logging_obj.should_run_prompt_management_hooks(
            prompt_id=None, non_default_params={"vector_store_ids": []}
        )

        assert logging_obj.get_chat_completion_prompt(
            model="gemini-2.5-flash",
            messages=messages,
            non_default_params={"vector_store_ids": []},
            prompt_variables=None,
            prompt_id=None,
        ) == ("gemini-2.5-flash", messages, {"vector_store_ids": []})

        assert dotprompt_manager.get_chat_completion_prompt(
            model="gemini-2.5-flash",
            messages=messages,
            non_default_params={},
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        ) == ("gemini-2.5-flash", messages, {})

        assert not arize_manager.should_run_prompt_management(
            prompt_id=None, prompt_spec=None, dynamic_callback_params={}
        )

        assert logging_obj.should_run_prompt_management_hooks(
            prompt_id=None, non_default_params={"vector_store_ids": ["vs_123"]}
        )
        selected_logger = logging_obj.get_custom_logger_for_prompt_management(
            model="gemini-2.5-flash",
            non_default_params={"vector_store_ids": ["vs_123"]},
            prompt_id=None,
            dynamic_callback_params={},
        )
        assert isinstance(selected_logger, VectorStorePreCallHook)

        assert logging_obj._prompt_manager_runs_without_prompt_id(
            logger=BaseVectorStore(), prompt_spec=None, dynamic_callback_params=None
        )
        assert not logging_obj._prompt_manager_runs_without_prompt_id(
            logger=selected_logger, prompt_spec=None, dynamic_callback_params=None
        )
        assert not logging_obj._prompt_manager_runs_without_prompt_id(
            logger=dotprompt_manager, prompt_spec=None, dynamic_callback_params=None
        )
        assert not logging_obj._prompt_manager_runs_without_prompt_id(
            logger=arize_manager, prompt_spec=None, dynamic_callback_params=None
        )

        assert isinstance(
            logging_obj.get_custom_logger_for_prompt_management(
                model="gemini-2.5-flash",
                non_default_params={},
                prompt_id="stem",
                dynamic_callback_params={},
            ),
            DotpromptManager,
        )
    finally:
        for manager in (dotprompt_manager, arize_manager):
            litellm.logging_callback_manager.remove_callback_from_list_by_object(litellm.callbacks, manager)
            litellm.logging_callback_manager.remove_callback_from_list_by_object(
                litellm._async_success_callback, manager
            )
        for hook in [cb for cb in litellm.callbacks if isinstance(cb, VectorStorePreCallHook)]:
            litellm.logging_callback_manager.remove_callback_from_list_by_object(litellm.callbacks, hook)


def test_newrelic_dispatch_prefers_otel_v2_when_flag_on(monkeypatch):
    """With LITELLM_OTEL_V2 on and operator credentials present, the "newrelic"
    callback builds the OTel v2 logger (per-team credential routing); with the
    flag off (default) it keeps the legacy agent-based logger, so existing
    deployments are untouched."""
    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.litellm_core_utils import litellm_logging as logging_module

    logging_module._in_memory_loggers.clear()
    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("NEW_RELIC_LICENSE_KEY", "test-license-key")
    is_otel_v2_enabled.cache_clear()
    try:
        v2_logger = logging_module._init_custom_logger_compatible_class(
            logging_integration="newrelic",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        assert isinstance(v2_logger, OpenTelemetryV2)
        assert v2_logger.callback_name == "newrelic"
        # Same name resolves to the same instance, not a second logger.
        again = logging_module._init_custom_logger_compatible_class(
            logging_integration="newrelic",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        assert again is v2_logger
    finally:
        logging_module._in_memory_loggers.clear()
        monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
        is_otel_v2_enabled.cache_clear()


def test_mixpanel_dispatch_needs_otel_v2_and_builds_one_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.litellm_core_utils import litellm_logging as logging_module

    def built() -> object:
        return logging_module.build_custom_logger_compatible_class(
            "mixpanel", internal_usage_cache=None, llm_router=None
        )

    logging_module._in_memory_loggers.clear()
    monkeypatch.setenv("MIXPANEL_PROJECT_TOKEN", "test-token")
    monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
    is_otel_v2_enabled.cache_clear()
    try:
        with pytest.raises(ValueError, match="LITELLM_OTEL_V2"):
            built()
        assert logging_module.get_custom_logger_compatible_class("mixpanel") is None

        monkeypatch.setenv("LITELLM_OTEL_V2", "true")
        is_otel_v2_enabled.cache_clear()
        logger: Final = built()
        assert isinstance(logger, OpenTelemetryV2)
        assert logger.callback_name == "mixpanel"
        assert built() is logger
        assert logging_module.get_custom_logger_compatible_class("mixpanel") is logger
    finally:
        logging_module._in_memory_loggers.clear()
        monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
        is_otel_v2_enabled.cache_clear()


def test_newrelic_dispatch_keeps_legacy_agent_when_flag_off(monkeypatch):
    from litellm.integrations.newrelic import NewRelicLogger
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.litellm_core_utils import litellm_logging as logging_module

    logging_module._in_memory_loggers.clear()
    monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
    is_otel_v2_enabled.cache_clear()
    try:
        legacy = logging_module._init_custom_logger_compatible_class(
            logging_integration="newrelic",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        assert isinstance(legacy, NewRelicLogger)
    finally:
        logging_module._in_memory_loggers.clear()
        is_otel_v2_enabled.cache_clear()


def test_get_custom_logger_compatible_class_finds_v2_newrelic(monkeypatch):
    """Under LITELLM_OTEL_V2 the "newrelic" instance is an OpenTelemetryV2; the
    cached-lookup must find it or hook resolution (post-call failure/success
    hooks) silently skips the callback."""
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.litellm_core_utils import litellm_logging as logging_module

    logging_module._in_memory_loggers.clear()
    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("NEW_RELIC_LICENSE_KEY", "test-license-key")
    is_otel_v2_enabled.cache_clear()
    try:
        created = logging_module._init_custom_logger_compatible_class(
            logging_integration="newrelic",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        found = logging_module.get_custom_logger_compatible_class("newrelic")
        assert found is created
    finally:
        logging_module._in_memory_loggers.clear()
        monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
        is_otel_v2_enabled.cache_clear()


class _ClientError(Exception):
    def __init__(self, status_code, message):
        self.status_code = status_code
        self.message = message
        super().__init__(message)


def _raise_and_catch(exc):
    try:
        raise exc
    except Exception as caught:
        return caught


def test_get_error_information_skips_traceback_for_expected_4xx(monkeypatch):
    """Regression for LIT-6043: expected client (4xx) errors must not pay for
    traceback.format_tb on every rejected request unless
    litellm.log_client_error_tracebacks is enabled."""
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    client_exc = _raise_and_catch(_ClientError(status_code=403, message="team does not allow model"))
    assert client_exc.__traceback__ is not None
    result = StandardLoggingPayloadSetup.get_error_information(client_exc)
    assert result["traceback"] == ""

    server_exc = _raise_and_catch(_ClientError(status_code=500, message="boom"))
    result = StandardLoggingPayloadSetup.get_error_information(server_exc)
    assert "test_litellm_logging" in result["traceback"]

    monkeypatch.setattr(litellm, "log_client_error_tracebacks", True)
    result = StandardLoggingPayloadSetup.get_error_information(client_exc)
    assert "test_litellm_logging" in result["traceback"]


def test_get_error_information_keeps_traceback_for_provider_4xx():
    """Regression for LIT-6163: a 4xx the provider returned (invalid deployment
    key, upstream validation) is an operator problem, so its traceback must
    survive the expected-client-error gate and reach every payload consumer."""
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    assert litellm.log_client_error_tracebacks is False
    provider_exc = _raise_and_catch(
        litellm.AuthenticationError(
            message="AnthropicException - API key is invalid.", llm_provider="anthropic", model="claude-haiku-4-5"
        )
    )
    result = StandardLoggingPayloadSetup.get_error_information(provider_exc)
    assert result["error_code"] == "401"
    assert result["llm_provider"] == "anthropic"
    assert "test_litellm_logging" in result["traceback"]


def test_get_error_information_keeps_traceback_for_unmapped_provider_4xx():
    """Regression for LIT-6163 on /v1/messages: that route logs the provider's
    raw BaseLLMException (no llm_provider), which still keeps its traceback."""
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
    from litellm.llms.anthropic.common_utils import AnthropicError

    assert litellm.log_client_error_tracebacks is False
    raw_provider_exc = _raise_and_catch(AnthropicError(status_code=401, message='{"type":"authentication_error"}'))
    result = StandardLoggingPayloadSetup.get_error_information(raw_provider_exc)
    assert result["error_code"] == "401"
    assert result["error_class"] == "AnthropicError"
    assert "test_litellm_logging" in result["traceback"]


def test_get_error_information_skips_traceback_for_budget_rejection_with_provider():
    """A key-over-budget 422 is the proxy's own rejection even after the auth
    handler stamps the requested model's provider onto it, so it stays cheap."""
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    assert litellm.log_client_error_tracebacks is False
    over_budget = _raise_and_catch(
        litellm.BudgetExceededError(current_cost=0.01, max_budget=0.0, llm_provider="anthropic")
    )
    result = StandardLoggingPayloadSetup.get_error_information(over_budget)
    assert result["error_code"] == "422"
    assert result["llm_provider"] == "anthropic"
    assert result["traceback"] == ""


def test_failure_handler_helper_fn_builds_payload_once_per_exception():
    """Regression for LIT-6043: async and sync failure handlers both call
    _failure_handler_helper_fn for the same failed request; the standardized
    payload must be built once, not once per handler."""
    obj = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hey"}],
        stream=False,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="lit-6043-1",
        function_id="f",
    )
    exc = _raise_and_catch(_ClientError(status_code=400, message="invalid model"))
    obj._failure_handler_helper_fn(exception=exc, traceback_exception="")
    first_payload = obj.model_call_details["standard_logging_object"]
    assert first_payload is not None
    obj._failure_handler_helper_fn(exception=exc, traceback_exception="")
    assert obj.model_call_details["standard_logging_object"] is first_payload

    other_exc = _raise_and_catch(_ClientError(status_code=429, message="rate limited"))
    obj._failure_handler_helper_fn(exception=other_exc, traceback_exception="")
    assert obj.model_call_details["standard_logging_object"] is not first_payload


@pytest.mark.asyncio
async def test_sync_failure_handler_reuses_payload_after_callable_async_callback():
    """Regression for LIT-6886: the proxy runs async_failure_handler, then the threaded
    failure_handler, for every rejected request. A plain-function async callback (the
    Router registers one) is dispatched through CustomLogger.async_log_event, which
    restamps log_event_type on the shared model_call_details; the sync handler then
    rebuilt the standardized payload, doubling the redaction and payload cost of a 403."""
    router_style_callback = AsyncMock()
    obj = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hey"}],
        stream=False,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="lit-6886-1",
        function_id="f",
        dynamic_async_failure_callbacks=[router_style_callback],
    )
    exc = _raise_and_catch(_ClientError(status_code=403, message="key not allowed to access model"))
    await obj.async_failure_handler(exception=exc, traceback_exception="")
    first_payload = obj.model_call_details["standard_logging_object"]
    assert first_payload is not None
    assert router_style_callback.await_count == 1

    obj.failure_handler(exc, "")
    assert obj.model_call_details["standard_logging_object"] is first_payload


@pytest.mark.asyncio
async def test_prompt_hook_injection_marker_recorded_for_every_surface(logging_obj):
    """The savings gate reads litellm_gateway_injected_cache from the request's
    metadata bucket. Recording lives in the shared prompt-hook wrappers, so chat,
    /v1/responses, router prompt deployments, and proxy prompt templates all mark
    injected requests the same way; a hook that injects nothing leaves no marker.
    A pass that runs before deployment choice declares it and gets the every-deployment
    sentinel, which a later per-deployment pass never narrows."""
    from litellm.integrations.custom_prompt_management import CustomPromptManagement

    class _InjectingHook(CustomPromptManagement):
        def get_chat_completion_prompt(
            self,
            model,
            messages,
            non_default_params,
            prompt_id,
            prompt_variables,
            dynamic_callback_params,
            prompt_label=None,
            prompt_version=None,
            prompt_spec=None,
        ):
            marked = [{**messages[0], "cache_control": {"type": "ephemeral"}}, *messages[1:]]
            return model, marked, non_default_params

        async def async_get_chat_completion_prompt(
            self,
            model,
            messages,
            non_default_params,
            prompt_id,
            prompt_variables,
            dynamic_callback_params,
            litellm_logging_obj=None,
            tools=None,
            prompt_label=None,
            prompt_version=None,
            prompt_spec=None,
        ):
            return self.get_chat_completion_prompt(
                model, messages, non_default_params, prompt_id, prompt_variables, dynamic_callback_params
            )

    class _PassthroughHook(CustomPromptManagement):
        def get_chat_completion_prompt(
            self,
            model,
            messages,
            non_default_params,
            prompt_id,
            prompt_variables,
            dynamic_callback_params,
            prompt_label=None,
            prompt_version=None,
            prompt_spec=None,
        ):
            return model, messages, non_default_params

    request_kwargs = {"metadata": {}, "model_info": {"id": "dep-of-this-attempt"}}
    _, marked, _ = await logging_obj.async_get_chat_completion_prompt(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "hi"}],
        non_default_params={},
        prompt_variables=None,
        prompt_management_logger=_InjectingHook(),
        request_kwargs=request_kwargs,
    )
    assert request_kwargs["metadata"]["litellm_gateway_injected_cache"] == "dep-of-this-attempt"

    logging_obj.get_chat_completion_prompt(
        model="claude-sonnet-5",
        messages=marked,
        non_default_params={},
        prompt_variables=None,
        prompt_management_logger=_PassthroughHook(),
        request_kwargs=request_kwargs,
    )
    assert request_kwargs["metadata"]["litellm_gateway_injected_cache"] == "dep-of-this-attempt"

    untouched = {"metadata": {}}
    logging_obj.get_chat_completion_prompt(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "hi"}],
        non_default_params={},
        prompt_variables=None,
        prompt_management_logger=_PassthroughHook(),
        request_kwargs=untouched,
    )
    assert "litellm_gateway_injected_cache" not in untouched["metadata"]

    pre_choice = {"metadata": {}, "model_info": {"id": "dep-of-this-attempt"}}
    logging_obj.get_chat_completion_prompt(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "hi"}],
        non_default_params={},
        prompt_variables=None,
        prompt_management_logger=_InjectingHook(),
        request_kwargs=pre_choice,
        injected_for_every_deployment=True,
    )
    assert pre_choice["metadata"]["litellm_gateway_injected_cache"] == ""

    await logging_obj.async_get_chat_completion_prompt(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "a fresh turn"}],
        non_default_params={},
        prompt_variables=None,
        prompt_management_logger=_InjectingHook(),
        request_kwargs=pre_choice,
    )
    assert pre_choice["metadata"]["litellm_gateway_injected_cache"] == ""


def _responses_ws_logging_obj(model: str = "gpt-4o") -> LitellmLogging:
    return LitellmLogging(
        model=model,
        messages=[],
        stream=False,
        call_type=CallTypes.aresponses_websocket.value,
        start_time=time.time(),
        litellm_call_id="responses-ws-usage-test",
        function_id="responses-ws-usage-test",
    )


def test_normalize_logging_result_extracts_usage_for_responses_websocket(monkeypatch):
    """LIT-6512: native /v1/responses WebSocket sessions logged $0 spend because the usage
    carried by stored response.completed events was never extracted. The session must cost
    exactly what the same usage costs over HTTP /v1/responses, discounts included."""
    monkeypatch.setattr(litellm, "cost_discount_config", {"openai": 0.5})
    logging_obj = _responses_ws_logging_obj()
    events = [
        {"type": "response.created", "response": {}},
        {
            "type": "response.completed",
            "response": {"usage": {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140}},
        },
        {
            "type": "response.completed",
            "response": {"usage": {"input_tokens": 60, "output_tokens": 10, "total_tokens": 70}},
        },
    ]

    normalized = logging_obj.normalize_logging_result(result=events)

    assert isinstance(normalized, LiteLLMRealtimeStreamLoggingObject)
    assert normalized.usage.prompt_tokens == 160
    assert normalized.usage.completion_tokens == 50

    ws_cost = litellm.completion_cost(
        completion_response=normalized,
        model="gpt-4o",
        call_type=CallTypes.aresponses_websocket.value,
        custom_llm_provider="openai",
    )
    http_cost = litellm.completion_cost(
        completion_response=ResponsesAPIResponse(
            id="resp-6512",
            created_at=1700000000,
            output=[],
            usage=ResponseAPIUsage(input_tokens=160, output_tokens=50, total_tokens=210),
        ),
        model="gpt-4o",
        call_type=CallTypes.aresponses.value,
        custom_llm_provider="openai",
    )
    assert ws_cost > 0
    assert ws_cost == http_cost


def test_normalize_logging_result_bills_incomplete_responses_websocket_turns():
    """LIT-6512: a turn cut short by max_output_tokens ends in response.incomplete, which
    OpenAI bills, so its usage counts toward the session like a completed turn."""
    events = [
        {
            "type": "response.created",
            "response": {"usage": {"input_tokens": 999, "output_tokens": 999, "total_tokens": 1998}},
        },
        {
            "type": "response.incomplete",
            "response": {"usage": {"input_tokens": 15, "output_tokens": 16, "total_tokens": 31}},
        },
        {
            "type": "response.completed",
            "response": {"usage": {"input_tokens": 40, "output_tokens": 4, "total_tokens": 44}},
        },
        {"type": "response.failed", "response": {"usage": None}},
    ]

    normalized = _responses_ws_logging_obj().normalize_logging_result(result=events)

    assert isinstance(normalized, LiteLLMRealtimeStreamLoggingObject)
    assert normalized.usage.prompt_tokens == 55
    assert normalized.usage.completion_tokens == 20
    assert normalized.usage.total_tokens == 75


def test_normalize_logging_result_prices_responses_websocket_at_returned_service_tier():
    """Issue #41299: a WebSocket turn billed at priority tier reported it on
    response.completed.response.service_tier, but the logging object dropped it and the
    session was priced at the default tier."""
    events = [
        {"type": "response.created", "response": {}},
        {
            "type": "response.completed",
            "response": {
                "service_tier": "priority",
                "usage": {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
            },
        },
    ]

    normalized = _responses_ws_logging_obj(model="gpt-5.4").normalize_logging_result(result=events)

    assert isinstance(normalized, LiteLLMRealtimeStreamLoggingObject)
    assert normalized.service_tier == "priority"

    usage = ResponseAPIUsage(input_tokens=100, output_tokens=40, total_tokens=140)
    ws_cost = litellm.completion_cost(
        completion_response=normalized,
        model="gpt-5.4",
        call_type=CallTypes.aresponses_websocket.value,
        custom_llm_provider="openai",
    )
    priority_http_cost = litellm.completion_cost(
        completion_response=ResponsesAPIResponse(
            id="resp-priority",
            created_at=1700000000,
            output=[],
            service_tier="priority",
            usage=usage,
        ),
        model="gpt-5.4",
        call_type=CallTypes.aresponses.value,
        custom_llm_provider="openai",
    )
    default_http_cost = litellm.completion_cost(
        completion_response=ResponsesAPIResponse(
            id="resp-default",
            created_at=1700000000,
            output=[],
            service_tier="default",
            usage=usage,
        ),
        model="gpt-5.4",
        call_type=CallTypes.aresponses.value,
        custom_llm_provider="openai",
    )

    assert ws_cost == priority_http_cost
    assert priority_http_cost > default_http_cost


def test_get_standard_logging_object_payload_reads_overhead_from_logging_obj_for_dict_results(logging_obj):
    """LIT-5466: /v1/messages returns a plain dict with no _hidden_params, so the overhead
    recorded on the logging object must reach hidden_params.litellm_overhead_time_ms (SpendLogs)."""
    import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    logging_obj.set_response_timing_metrics({"_response_ms": 1000.0, "litellm_overhead_time_ms": 100.0})
    now = datetime.datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={"litellm_call_id": "call-1", "model": "gpt-4o", "messages": []},
        init_response_obj={"id": "msg_1", "type": "message", "role": "assistant", "content": []},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["hidden_params"]["litellm_overhead_time_ms"] == 100.0


@pytest.mark.parametrize(
    ("stamped_overhead_ms", "first_chunk_overhead_ms", "expected_overhead_ms"),
    (
        (100.0, 25.5, 125.5),
        (None, 25.5, None),
    ),
)
def test_get_standard_logging_object_payload_adds_first_chunk_work_to_overhead(
    logging_obj, stamped_overhead_ms, first_chunk_overhead_ms, expected_overhead_ms
):
    """The overhead stamped when the stream object came back misses the hook and cost injection on
    the first chunk, the delay every chunk the client sees inherits, so that one chunk's work is
    added on top. With no stamped overhead the first chunk work alone is not reported."""
    import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    logging_obj.set_response_timing_metrics(
        {"_response_ms": 1000.0}
        if stamped_overhead_ms is None
        else {"_response_ms": 1000.0, "litellm_overhead_time_ms": stamped_overhead_ms}
    )
    logging_obj.first_chunk_overhead_ms = first_chunk_overhead_ms
    now = datetime.datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={"litellm_call_id": "call-1", "model": "gpt-4o", "messages": []},
        init_response_obj={"id": "msg_1", "type": "message", "role": "assistant", "content": []},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["hidden_params"]["litellm_overhead_time_ms"] == expected_overhead_ms


def test_get_standard_logging_object_payload_survives_logging_obj_without_timing_metrics(logging_obj):
    """The payload is built inside a blanket except that returns None, so a logging object without
    the timing carrier (custom subclasses, older pickles) must not silently drop every spend log."""
    import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    del logging_obj.response_timing_metrics
    now = datetime.datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={"litellm_call_id": "call-1", "model": "gpt-4o", "messages": []},
        init_response_obj={"id": "msg_1", "type": "message", "role": "assistant", "content": []},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["hidden_params"]["litellm_overhead_time_ms"] is None


@pytest.mark.parametrize(
    ("header_name", "header_source"),
    (
        ("x-amzn-RequestId", "response"),
        ("x-request-id", "response"),
        ("request-id", "response"),
        ("x-ms-request-id", "response"),
        ("apim-request-id", "response"),
        ("x-goog-request-id", "response"),
        ("cf-ray", "response"),
        ("X-Request-Id", "litellm_response_headers"),
        ("X-MS-Request-ID", "headers"),
    ),
)
def test_failure_standard_logging_payload_captures_provider_request_id(
    logging_obj: LitellmLogging,
    header_name: str,
    header_source: Literal["response", "litellm_response_headers", "headers"],
):
    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    request_id = "provider-request-123"
    request = httpx.Request("POST", "https://provider.example/v1/chat/completions")
    response = httpx.Response(429, headers={header_name: request_id}, request=request)
    provider_error = httpx.HTTPStatusError("provider error", request=request, response=response)
    if header_source == "litellm_response_headers":
        response.headers.clear()
        provider_error.litellm_response_headers = {header_name: request_id}
    elif header_source == "headers":
        response.headers.clear()
        provider_error.headers = {header_name: request_id}
    now = datetime.datetime.now()

    payload = get_standard_logging_object_payload(
        kwargs={"litellm_call_id": "call-1", "model": "test-model", "messages": []},
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="failure",
        original_exception=provider_error,
    )

    assert payload is not None
    assert payload["error_information"] is not None
    assert payload["error_information"]["error_provider_request_id"] == request_id


def test_get_error_information_ignores_unsupported_headers() -> None:
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    request = httpx.Request("POST", "https://provider.example/v1/chat/completions")
    response = httpx.Response(429, headers={"retry-after": "3"}, request=request)
    provider_error = httpx.HTTPStatusError("provider error", request=request, response=response)

    error_information = StandardLoggingPayloadSetup.get_error_information(provider_error)

    assert error_information["error_provider_request_id"] is None


def test_get_error_information_uses_header_precedence_and_fallback() -> None:
    from litellm.exceptions import RateLimitError
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    request = httpx.Request("POST", "https://provider.example/v1/chat/completions")
    response = httpx.Response(
        429,
        headers={"x-request-id": "response-id", "x-amzn-requestid": "amazon-id"},
        request=request,
    )
    provider_error = RateLimitError(
        message="provider error",
        llm_provider="test-provider",
        model="test-model",
        response=response,
        headers={"retry-after": "3"},
    )

    error_information = StandardLoggingPayloadSetup.get_error_information(provider_error)

    assert error_information["error_provider_request_id"] == "amazon-id"


def test_get_error_information_ignores_malformed_headers() -> None:
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    provider_error = Exception("provider error")
    provider_error.headers = [("x-request-id", "provider-request-123")]

    error_information = StandardLoggingPayloadSetup.get_error_information(provider_error)

    assert error_information["error_provider_request_id"] is None


def test_get_provider_request_id_ignores_header_lookup_errors() -> None:
    from litellm.litellm_core_utils.litellm_logging import _get_provider_request_id

    class HeaderLookupError(Exception):
        @property
        def response(self) -> object:
            raise RuntimeError("headers unavailable")

    assert _get_provider_request_id(HeaderLookupError("provider error")) is None


def test_get_standard_logging_object_payload_failure_status_keeps_overhead_none(logging_obj):
    """A post_call guardrail can fail the request after the upstream call succeeded; the failure
    payload keeps litellm_overhead_time_ms None, matching responses that carry their own _hidden_params."""
    import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    logging_obj.set_response_timing_metrics({"_response_ms": 1000.0, "litellm_overhead_time_ms": 100.0})
    now = datetime.datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={"litellm_call_id": "call-1", "model": "gpt-4o", "messages": []},
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="failure",
    )

    assert payload is not None
    assert payload["hidden_params"]["litellm_overhead_time_ms"] is None


def test_get_standard_logging_object_payload_prefers_response_hidden_params_overhead(logging_obj):
    """A response that carries its own litellm_overhead_time_ms (chat completions) wins over the logging object."""
    import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        get_standard_logging_object_payload,
    )

    logging_obj.set_response_timing_metrics({"_response_ms": 1000.0, "litellm_overhead_time_ms": 100.0})
    response = ModelResponse()
    response._hidden_params = {"litellm_overhead_time_ms": 5.0}
    now = datetime.datetime.now()
    payload = get_standard_logging_object_payload(
        kwargs={"litellm_call_id": "call-1", "model": "gpt-4o", "messages": []},
        init_response_obj=response,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["hidden_params"]["litellm_overhead_time_ms"] == 5.0


def test_response_timing_metrics_survive_deepcopy(logging_obj):
    """Proxy pre-call hooks deep-copy the logging object; the timing carrier must stay copyable."""
    import copy

    assert logging_obj.response_timing_metrics == {}
    logging_obj.set_response_timing_metrics({"_response_ms": 12.5})

    assert copy.deepcopy(logging_obj).response_timing_metrics == {"_response_ms": 12.5}


def test_passthrough_embeddings_result_swapped_for_callbacks():
    """
    Regression: for gigachat passthrough /embeddings, normalize_logging_result
    produces an EmbeddingResponse, but the result swap only accepted
    ModelResponse, so callbacks kept receiving the raw httpx.Response (which
    crashes attribute readers like OTEL). The swap must cover
    EmbeddingResponse too.
    """
    import datetime as dt

    from litellm.types.utils import EmbeddingResponse

    logging_obj = LitellmLogging(
        model="EmbeddingsGigaR",
        messages=[],
        stream=False,
        call_type="allm_passthrough_route",
        start_time=time.time(),
        litellm_call_id="passthrough-embed-call-id",
        function_id="passthrough-embed-fn-id",
    )
    logging_obj.update_environment_variables(
        litellm_params={},
        optional_params={},
        model="EmbeddingsGigaR",
        custom_llm_provider="gigachat",
        endpoint="/embeddings",
        request_data={"model": "EmbeddingsGigaR", "input": ["hello"]},
        input=["hello"],
    )

    httpx_response = httpx.Response(
        200,
        json={
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "embedding": [0.1, 0.2, 0.3],
                    "index": 0,
                    "usage": {"prompt_tokens": 5},
                }
            ],
            "model": "EmbeddingsGigaR",
        },
        request=httpx.Request("POST", "https://gigachat.devices.sberbank.ru/api/v1/embeddings"),
    )

    _, _, swapped_result = logging_obj._success_handler_helper_fn(
        result=httpx_response,
        start_time=dt.datetime.now(),
        end_time=dt.datetime.now(),
        cache_hit=False,
    )

    assert isinstance(swapped_result, EmbeddingResponse)
    assert swapped_result.data[0]["embedding"] == [0.1, 0.2, 0.3]


_PUBLISHED_BATCH_MODEL: Final = "lit-published-batch-tier-model"
_PUBLISHED_BATCH_DEPLOYMENT: Final = f"openai/{_PUBLISHED_BATCH_MODEL}"
_PUBLISHED_BATCH_RATES: Final = MappingProxyType(
    {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 2e-6,
        "output_cost_per_token": 8e-6,
        "input_cost_per_token_batches": 1.1e-6,
        "output_cost_per_token_batches": 4.1e-6,
        "cache_read_input_token_cost_batches": 1.2e-7,
        "cache_creation_input_token_cost_batches": 1.3e-6,
        "input_cost_per_token_above_200k_tokens_batches": 2.1e-6,
        "output_cost_per_token_above_200k_tokens_batches": 5.1e-6,
        "cache_read_input_token_cost_above_200k_tokens_batches": 2.2e-7,
        "input_cost_per_token_above_272k_tokens_batches": 3.1e-6,
        "output_cost_per_token_above_272k_tokens_batches": 7.1e-6,
        "cache_read_input_token_cost_above_272k_tokens_batches": 3.2e-7,
        "cache_creation_input_token_cost_above_272k_tokens_batches": 3.3e-6,
    }
)
_PUBLISHED_INPUT_BATCH_KEYS: Final = (
    "input_cost_per_token_batches",
    "input_cost_per_token_above_200k_tokens_batches",
    "input_cost_per_token_above_272k_tokens_batches",
    "cache_read_input_token_cost_batches",
    "cache_read_input_token_cost_above_200k_tokens_batches",
    "cache_read_input_token_cost_above_272k_tokens_batches",
    "cache_creation_input_token_cost_batches",
    "cache_creation_input_token_cost_above_272k_tokens_batches",
)
_PUBLISHED_OUTPUT_BATCH_KEYS: Final = (
    "output_cost_per_token_batches",
    "output_cost_per_token_above_200k_tokens_batches",
    "output_cost_per_token_above_272k_tokens_batches",
)


@pytest.fixture
def _published_batch_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.register_model(
        model_cost={_PUBLISHED_BATCH_MODEL: {**_PUBLISHED_BATCH_RATES}}, persist_across_reloads=False
    )


def _batch_deployment_id(custom_pricing: dict[str, float]) -> str:
    from litellm import Router

    router: Final = Router(
        model_list=[
            {
                "model_name": "published-batch",
                "litellm_params": {"model": _PUBLISHED_BATCH_DEPLOYMENT, "api_key": "sk-test", **custom_pricing},
            }
        ]
    )
    return router.model_list[0]["model_info"]["id"]


def test_deployment_pricing_model_info_carries_every_published_input_batch_rate_when_only_output_is_declared(
    _published_batch_model: None,
) -> None:
    from litellm.litellm_core_utils.litellm_logging import deployment_pricing_model_info

    info: Final = deployment_pricing_model_info(
        _batch_deployment_id({"output_cost_per_token_batches": 4e-6}), _PUBLISHED_BATCH_DEPLOYMENT
    )

    assert info is not None
    assert {key: info[key] for key in _PUBLISHED_INPUT_BATCH_KEYS} == {
        key: _PUBLISHED_BATCH_RATES[key] for key in _PUBLISHED_INPUT_BATCH_KEYS
    }
    assert info["output_cost_per_token_batches"] == 4e-6
    assert info["output_cost_per_token_above_272k_tokens_batches"] is None


def test_deployment_pricing_model_info_carries_the_published_output_batch_tier_when_only_input_is_declared(
    _published_batch_model: None,
) -> None:
    from litellm.litellm_core_utils.litellm_logging import deployment_pricing_model_info

    info: Final = deployment_pricing_model_info(
        _batch_deployment_id({"input_cost_per_token_batches": 1e-6}), _PUBLISHED_BATCH_DEPLOYMENT
    )

    assert info is not None
    assert {key: info[key] for key in _PUBLISHED_OUTPUT_BATCH_KEYS} == {
        key: _PUBLISHED_BATCH_RATES[key] for key in _PUBLISHED_OUTPUT_BATCH_KEYS
    }
    assert info["input_cost_per_token_batches"] == 1e-6
    assert info["input_cost_per_token_above_272k_tokens_batches"] is None
    assert info["cache_read_input_token_cost_batches"] is None
    assert info["cache_creation_input_token_cost_batches"] is None


def test_batch_cost_calculator_bills_the_carried_output_tier_when_the_deployment_declares_its_own_input_rate(
    _published_batch_model: None,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import deployment_pricing_model_info
    from litellm.types.utils import Usage

    info: Final = deployment_pricing_model_info(
        _batch_deployment_id({"input_cost_per_token": 5e-6}), _PUBLISHED_BATCH_DEPLOYMENT
    )
    assert info is not None

    prompt_cost, completion_cost = batch_cost_calculator(
        usage=Usage(prompt_tokens=300_000, completion_tokens=10, total_tokens=300_010),
        model=_PUBLISHED_BATCH_DEPLOYMENT,
        custom_llm_provider="openai",
        model_info=info,
    )

    assert prompt_cost == pytest.approx(300_000 * 5e-6 / 2)
    assert completion_cost == pytest.approx(
        10 * _PUBLISHED_BATCH_RATES["output_cost_per_token_above_272k_tokens_batches"]
    )


@pytest.mark.parametrize(
    "tier_key",
    ["input_cost_per_token_above_200k_tokens_batches", "input_cost_per_token_above_272k_tokens_batches"],
)
def test_deployment_pricing_model_info_honors_a_tier_only_batch_override_over_the_published_flat_rates(
    _published_batch_model: None, tier_key: str
) -> None:
    from litellm.litellm_core_utils.litellm_logging import deployment_pricing_model_info

    info: Final = deployment_pricing_model_info(_batch_deployment_id({tier_key: 1e-3}), _PUBLISHED_BATCH_DEPLOYMENT)
    carried_keys: Final = tuple(
        key for key in (*_PUBLISHED_INPUT_BATCH_KEYS, *_PUBLISHED_OUTPUT_BATCH_KEYS) if key != tier_key
    )

    assert info is not None
    assert info[tier_key] == 1e-3
    assert {key: info[key] for key in carried_keys} == {key: _PUBLISHED_BATCH_RATES[key] for key in carried_keys}


@pytest.mark.parametrize(
    "override_key",
    (
        "output_cost_per_token_above_200k_tokens_batches",
        "cache_read_input_token_cost_above_200k_tokens_batches",
        "cache_creation_input_token_cost_above_200k_tokens_batches",
    ),
)
def test_deployment_pricing_model_info_honors_a_200k_tier_batch_override(
    _published_batch_model: None, override_key: str
) -> None:
    from litellm.litellm_core_utils.litellm_logging import deployment_pricing_model_info

    info: Final = deployment_pricing_model_info(_batch_deployment_id({override_key: 1e-3}), _PUBLISHED_BATCH_DEPLOYMENT)
    carried_keys: Final = tuple(
        key for key in (*_PUBLISHED_INPUT_BATCH_KEYS, *_PUBLISHED_OUTPUT_BATCH_KEYS) if key != override_key
    )

    assert info is not None
    assert info[override_key] == 1e-3
    assert {key: info[key] for key in carried_keys} == {key: _PUBLISHED_BATCH_RATES[key] for key in carried_keys}


def test_deployment_pricing_model_info_keeps_custom_pricing_when_the_id_is_another_providers_builtin_model(
    _published_batch_model: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm import Router
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
    from litellm.litellm_core_utils.litellm_logging import deployment_pricing_model_info

    anthropic_model_id: Final = "pinned-anthropic-model"
    monkeypatch.setattr(litellm, "anthropic_models", {*litellm.anthropic_models, anthropic_model_id})
    assert get_llm_provider(anthropic_model_id)[1] == "anthropic", "the id alone must read as an anthropic model"
    declared_rates: Final = MappingProxyType(
        {
            "input_cost_per_token": 2.775e-06,
            "output_cost_per_token": 1.3875e-05,
            "input_cost_per_token_batches": 1.3875e-06,
            "output_cost_per_token_batches": 6.9375e-06,
        }
    )
    Router(
        model_list=[
            {
                "model_name": "colliding-id",
                "litellm_params": {"model": f"bedrock/{anthropic_model_id}", "aws_region_name": "us-east-1"},
                "model_info": {"id": anthropic_model_id, "litellm_provider": "bedrock", **declared_rates},
            }
        ]
    )

    info: Final = deployment_pricing_model_info(anthropic_model_id, f"bedrock/{anthropic_model_id}")

    assert info is not None, f"deployment pricing for id {anthropic_model_id!r} fell back to the global cost map"
    assert {key: info[key] for key in declared_rates} == dict(declared_rates)


def test_get_status_fields_ranks_guardrail_flagged_between_success_and_intervened():
    """LIT-6894: a non-blocking flagged verdict must outrank success in the
    request-level guardrail_status but never mask an intervention."""
    flagged = {"guardrail_status": "guardrail_flagged"}

    assert (
        _get_status_fields("success", [{"guardrail_status": "success"}, flagged], None)["guardrail_status"]
        == "guardrail_flagged"
    )
    assert (
        _get_status_fields("success", [flagged, {"guardrail_status": "guardrail_intervened"}], None)["guardrail_status"]
        == "guardrail_intervened"
    )


def test_get_error_information_redacts_provider_key_from_upstream_url():
    """A pass-through upstream failure logs the httpx traceback, whose message
    quotes the upstream URL with the provider key in its query string. That
    key must never reach spend logs or logging callbacks."""
    import traceback

    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    provider_key = "AIza" + "S" * 35
    upstream_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent?key={provider_key}"
    response = httpx.Response(400, request=httpx.Request("POST", upstream_url))
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as caught:
        upstream_error = caught
        upstream_traceback = traceback.format_exc()
    assert provider_key in upstream_traceback

    result = StandardLoggingPayloadSetup.get_error_information(
        original_exception=upstream_error, traceback_str=upstream_traceback
    )

    assert provider_key not in result["traceback"]
    assert provider_key not in result["error_message"]
    assert "REDACTED" in result["traceback"]
    assert "REDACTED" in result["error_message"]
    assert result["error_code"] == "400"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "azure", "anthropic", "bedrock", "responses"])
async def test_classifier_audit_matches_provider_transport(provider: str) -> None:
    import json

    from openai import AsyncAzureOpenAI, AsyncOpenAI

    from litellm.litellm_core_utils.classifier_logging import classifier_input_snapshot
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    outbound: Final = asyncio.Queue()
    logs: Final = asyncio.Queue()

    def respond(request: httpx.Request) -> httpx.Response:
        outbound.put_nowait(json.loads(request.content))
        content: Final = '{"tier":"SIMPLE"}'
        if provider == "responses":
            from litellm.responses.main import mock_responses_api_response

            return httpx.Response(200, json=mock_responses_api_response(content).model_dump())
        if provider == "anthropic":
            return httpx.Response(
                200,
                json={
                    "id": "msg-audit",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [{"type": "text", "text": content}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )
        if provider == "bedrock":
            return httpx.Response(
                200,
                json={
                    "output": {"message": {"role": "assistant", "content": [{"text": content}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                    "metrics": {"latencyMs": 1},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-audit",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-5.6",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    async def capture(kwargs, response_obj, start_time, end_time):
        logs.put_nowait(kwargs["standard_logging_object"])

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        handler: Final = AsyncHTTPHandler()
        await handler.close()
        handler.client = http_client
        client: Final = (
            AsyncAzureOpenAI(
                api_key="transport-only",
                azure_endpoint="https://azure.invalid",
                api_version="2025-04-01-preview",
                http_client=http_client,
            )
            if provider == "azure"
            else AsyncOpenAI(api_key="transport-only", http_client=http_client)
            if provider == "openai"
            else handler
        )
        model: Final = {
            "openai": "openai/gpt-5.6",
            "azure": "azure/gpt-5.6",
            "anthropic": "anthropic/claude-haiku-4-5",
            "bedrock": "bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
            "responses": "openai/gpt-5.6",
        }[provider]

        async def run(marker: str) -> None:
            if provider == "responses":
                await litellm.aresponses(
                    model=model,
                    api_key="transport-only",
                    client=client,
                    max_output_tokens=128,
                    instructions="classifier-rubric",
                    input=marker,
                    metadata={"internal_call_origin": "autorouter_classifier"},
                    proxy_server_request={"body": {}, "originating_request_masked": {"input": f"source-only-{marker}"}},
                    success_callback=[capture],
                    num_retries=0,
                )
                return
            await litellm.acompletion(
                model=model,
                api_key="transport-only",
                client=client,
                max_tokens=128,
                aws_access_key_id="transport-only",
                aws_secret_access_key="transport-only",
                aws_region_name="us-east-1",
                messages=[{"role": "system", "content": "classifier-rubric"}, {"role": "user", "content": marker}],
                metadata={"internal_call_origin": "autorouter_classifier"},
                proxy_server_request={"body": {}, "originating_request_masked": {"input": f"source-only-{marker}"}},
                success_callback=[capture],
                num_retries=0,
                **(
                    {"api_base": "https://azure.invalid", "api_version": "2025-04-01-preview"}
                    if provider == "azure"
                    else {}
                ),
                **(
                    {
                        "extra_body": {"audit_context": "provider-extra"},
                        "extra_headers": {"X-Audit": "header-only-secret"},
                    }
                    if provider in ("openai", "azure")
                    else {}
                ),
            )

        await asyncio.gather(run("request-one"), run("request-two"))
        requests: Final = await asyncio.wait_for(asyncio.gather(outbound.get(), outbound.get()), timeout=10)
        payloads: Final = await asyncio.wait_for(asyncio.gather(logs.get(), logs.get()), timeout=10)
        for payload in payloads:
            snapshot: Final = payload["classifier_input"]
            assert snapshot in requests
            assert "source-only" not in json.dumps(snapshot)
            assert "classifier-rubric" in json.dumps(snapshot)
            assert "transport-only" not in json.dumps(snapshot)
            assert "header-only-secret" not in json.dumps(snapshot)
            assert "SIMPLE" in json.dumps(payload["response"])
            marker: Final = "request-one" if "request-one" in json.dumps(snapshot) else "request-two"
            assert payload["originating_request_masked"] == {"input": f"source-only-{marker}"}
            assert classifier_input_snapshot(snapshot) is not None
        if provider not in ("openai", "azure", "responses"):
            assert all("system" in request for request in requests)


@pytest.mark.parametrize("redaction", ["none", "global", "request", "header"])
@pytest.mark.parametrize("status", ["success", "failure"])
@pytest.mark.parametrize("call_type", ["completion", "acompletion", "responses", "aresponses"])
def test_classifier_audit_obeys_message_logging_before_payload_emission(
    logging_obj, monkeypatch, redaction, status, call_type
):
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    monkeypatch.setattr(litellm, "turn_off_message_logging", redaction == "global")
    params: Final = {
        "metadata": {
            "internal_call_origin": "autorouter_classifier",
            **({"headers": {"x-litellm-enable-message-redaction": "true"}} if redaction == "header" else {}),
        },
        "proxy_server_request": {"body": {}, "originating_request_masked": {"input": "source-only"}},
    }
    logging_obj.call_type = call_type
    logging_obj.model_call_details["litellm_params"] = params
    logging_obj.model_call_details["standard_callback_dynamic_params"] = (
        {"turn_off_message_logging": True} if redaction == "request" else {}
    )
    logging_obj.pre_call(
        input=[], api_key=None, additional_args={"complete_input_dict": {"system": "rubric", "messages": []}}
    )
    now: Final = datetime.datetime.now()
    payload: Final = get_standard_logging_object_payload(
        kwargs={**logging_obj.model_call_details, "call_type": call_type},
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status=status,
    )
    assert payload is not None
    if redaction == "none":
        assert payload["classifier_input"] == {"system": "rubric", "messages": []}
        assert payload["originating_request_masked"] == {"input": "source-only"}
    else:
        assert "classifier_input" not in payload
        assert "originating_request_masked" not in payload


@pytest.mark.parametrize("strip", [True, False])
@pytest.mark.parametrize("turns_key", ["messages", "input"])
def test_classifier_audit_drops_attachments_only_under_strip_base64_files_from_logs(
    logging_obj: Logging, monkeypatch: pytest.MonkeyPatch, strip: bool, turns_key: str
) -> None:
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    question: Final = {"type": "text", "text": "What is in this scan"}
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    caller_body: Final = {"model": "auto", turns_key: [{"role": "user", "content": [question, image]}]}
    classifier_body: Final = {"contents": [{"parts": [{"inline_data": {"data": "QUJD"}}]}]}
    logging_obj.call_type = "acompletion"
    logging_obj.model_call_details["litellm_params"] = {
        "metadata": {"internal_call_origin": "autorouter_classifier"},
        "proxy_server_request": {"body": {}, "originating_request_masked": caller_body},
    }
    logging_obj.pre_call(input=[], api_key=None, additional_args={"complete_input_dict": classifier_body})
    now: Final = datetime.datetime(2026, 1, 1)

    payload: Final = get_standard_logging_object_payload(
        kwargs={**logging_obj.model_call_details, "call_type": "acompletion"},
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    logged: Final = {key: payload[key] for key in ("classifier_input", "originating_request_masked") if key in payload}
    assert logged == (
        {"originating_request_masked": {"model": "auto", turns_key: [{"role": "user", "content": [question]}]}}
        if strip
        else {"classifier_input": classifier_body, "originating_request_masked": caller_body}
    )


@pytest.mark.parametrize("call_type,origin", [("completion", None), ("aembedding", "autorouter_classifier")])
def test_classifier_audit_is_not_added_to_other_calls(logging_obj, call_type, origin):
    logging_obj.call_type = call_type
    logging_obj.model_call_details["litellm_params"] = {"metadata": {"internal_call_origin": origin}}
    logging_obj.pre_call(input=[], api_key=None, additional_args={"complete_input_dict": {"input": "embedding"}})
    assert logging_obj.classifier_input is None


def _run_while_a_thread_grows(target: dict, read: Callable[[], None], reads: int) -> None:
    import itertools
    import threading

    stop: Final = threading.Event()

    def grow() -> None:
        for counter in itertools.count():
            if stop.is_set():
                return
            key: Final = f"late_{counter % 64}"
            if key in target:
                del target[key]
            else:
                target[key] = counter

    writer: Final = threading.Thread(target=grow, daemon=True)
    previous_interval: Final = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    writer.start()
    try:
        for _ in range(reads):
            read()
    finally:
        stop.set()
        writer.join(timeout=5)
        sys.setswitchinterval(previous_interval)


def test_merge_litellm_metadata_survives_a_thread_growing_metadata_mid_merge():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    metadata: Final = {f"key_{i}": i for i in range(2000)}
    litellm_params: Final = {"metadata": metadata, "litellm_metadata": {"model_group": "gpt"}}

    def read() -> None:
        merged: Final = StandardLoggingPayloadSetup.merge_litellm_metadata(litellm_params)
        assert merged["key_1999"] == 1999
        assert merged["model_group"] == "gpt"

    _run_while_a_thread_grows(metadata, read, reads=300)


def test_get_additional_headers_survives_a_thread_growing_headers_mid_copy():
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    headers: Final = {f"llm_provider-x-custom-{i}": str(i) for i in range(2000)}
    headers["x-ratelimit-remaining-requests"] = "7"

    def read() -> None:
        copied: Final = StandardLoggingPayloadSetup.get_additional_headers(headers)
        assert copied is not None
        assert copied["x_ratelimit_remaining_requests"] == 7
        assert copied["llm_provider-x-custom-1999"] == "1999"

    _run_while_a_thread_grows(headers, read, reads=300)


def test_add_dynamic_callback_registers_once_per_list_without_touching_the_callers_list(logging_obj: LitellmLogging):
    callback: Final = CustomLogger()
    caller_owned: Final = ["langfuse"]
    logging_obj.dynamic_success_callbacks = caller_owned

    logging_obj.add_dynamic_callback(callback)
    logging_obj.add_dynamic_callback(callback)

    assert caller_owned == ["langfuse"]
    assert logging_obj.dynamic_success_callbacks == ["langfuse", callback]
    assert logging_obj.dynamic_input_callbacks == [callback]
    assert logging_obj.dynamic_async_success_callbacks == [callback]
    assert logging_obj.dynamic_failure_callbacks == [callback]
    assert logging_obj.dynamic_async_failure_callbacks == [callback]
    assert LitellmLogging._with_dynamic_callback(None, callback) == [callback]
    assert LitellmLogging._with_dynamic_callback((callback,), callback) == [callback]


class TestAzurePTUSpilloverCost:
    """Azure PTU deployments price tokens at zero because the reservation is billed flat.

    A request Azure spills onto pay-as-you-go capacity must bill per token instead, so
    the zeroed custom pricing has to be skipped when the provider reports spillover.
    """

    ROUTER_MODEL_ID: Final = "ptu-spill-router-model-id"
    SERVED_MODEL: Final = "azure/spill-served-model-ptu"
    PTU_DEPLOYMENT: Final = "azure/spill-ptu-deployment"
    PTU_MODEL_INFO: Final = {
        "id": ROUTER_MODEL_ID,
        "team_id": "team-1",
        "ptu_count": 100,
        "cost_per_ptu_per_hour": 1.0,
        "ptu_effective_from": "2026-01-01",
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }
    EXPECTED_SPILL_COST: Final = 100 * 2e-6 + 50 * 8e-6

    @staticmethod
    def _register_models() -> None:
        litellm.register_model(
            model_cost={
                TestAzurePTUSpilloverCost.ROUTER_MODEL_ID: {
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                    "litellm_provider": "azure",
                    "mode": "chat",
                },
                TestAzurePTUSpilloverCost.SERVED_MODEL: {
                    "input_cost_per_token": 2e-6,
                    "output_cost_per_token": 8e-6,
                    "litellm_provider": "azure",
                    "mode": "chat",
                },
            }
        )

    @staticmethod
    def _unregister_models() -> None:
        litellm.model_cost.pop(TestAzurePTUSpilloverCost.ROUTER_MODEL_ID, None)
        litellm.model_cost.pop(TestAzurePTUSpilloverCost.SERVED_MODEL, None)

    def _logging_obj(
        self, model_info: dict, *, flag: str, litellm_rate: float, monkeypatch, deployment: str | None = None
    ) -> LitellmLogging:
        monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", flag)
        obj = LitellmLogging(
            model=self.SERVED_MODEL,
            messages=[{"role": "user", "content": "Hi"}],
            stream=False,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="ptu-spill-1",
            function_id="f",
        )
        obj.update_environment_variables(
            model=self.SERVED_MODEL,
            user="",
            optional_params={},
            litellm_params={
                "api_base": "",
                "metadata": {"model_info": model_info, "deployment": deployment},
                "input_cost_per_token": litellm_rate,
                "output_cost_per_token": litellm_rate,
            },
            custom_llm_provider="azure",
        )
        return obj

    @staticmethod
    def _response() -> ModelResponse:
        from litellm.types.utils import Usage

        return ModelResponse(
            id="chatcmpl-spill-1",
            created=1234567890,
            model="spill-served-model-ptu",
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    def test_spillover_via_response_additional_headers_bills_per_token(self, monkeypatch) -> None:
        self._register_models()
        try:
            obj = self._logging_obj(dict(self.PTU_MODEL_INFO), flag="True", litellm_rate=0.0, monkeypatch=monkeypatch)
            response = self._response()
            response._hidden_params["additional_headers"] = {"llm_provider-x-ms-is-spilled-over": "true"}

            assert obj.response_cost_calculator(result=response) == pytest.approx(self.EXPECTED_SPILL_COST)
        finally:
            self._unregister_models()

    def test_spillover_via_streaming_response_headers_bills_per_token(self, monkeypatch) -> None:
        self._register_models()
        try:
            obj = self._logging_obj(dict(self.PTU_MODEL_INFO), flag="True", litellm_rate=0.0, monkeypatch=monkeypatch)
            obj.model_call_details["response_headers"] = {
                "x-ms-is-spilled-over": "true",
                "x-ms-spillover-from-deployment": "ptu-dep",
            }

            assert obj.response_cost_calculator(result=self._response()) == pytest.approx(self.EXPECTED_SPILL_COST)
        finally:
            self._unregister_models()

    def test_non_spilled_ptu_request_stays_zero_priced(self, monkeypatch) -> None:
        self._register_models()
        try:
            obj = self._logging_obj(dict(self.PTU_MODEL_INFO), flag="True", litellm_rate=0.0, monkeypatch=monkeypatch)

            assert obj.response_cost_calculator(result=self._response()) == 0.0
        finally:
            self._unregister_models()

    def test_spillover_header_without_the_flag_stays_zero_priced(self, monkeypatch) -> None:
        self._register_models()
        try:
            obj = self._logging_obj(dict(self.PTU_MODEL_INFO), flag="", litellm_rate=0.0, monkeypatch=monkeypatch)
            response = self._response()
            response._hidden_params["additional_headers"] = {"llm_provider-x-ms-is-spilled-over": "true"}

            assert obj.response_cost_calculator(result=response) == 0.0
        finally:
            self._unregister_models()

    def test_spillover_payload_reports_the_pay_as_you_go_entry_billing_used(self, monkeypatch) -> None:
        self._register_models()
        try:
            obj = self._logging_obj(dict(self.PTU_MODEL_INFO), flag="True", litellm_rate=0.0, monkeypatch=monkeypatch)
            response = self._response()
            response._hidden_params["additional_headers"] = {"llm_provider-x-ms-is-spilled-over": "true"}
            response_cost: Final = obj.response_cost_calculator(result=response)

            payload: Final = get_standard_logging_object_payload(
                kwargs={
                    "model": self.SERVED_MODEL,
                    "custom_llm_provider": "azure",
                    "litellm_params": obj.litellm_params,
                    "response_cost": response_cost,
                },
                init_response_obj=response,
                start_time=datetime.datetime.now(),
                end_time=datetime.datetime.now(),
                logging_obj=obj,
                status="success",
            )

            assert response_cost == pytest.approx(self.EXPECTED_SPILL_COST)
            assert payload is not None
            model_map_value: Final = payload["model_map_information"]["model_map_value"]
            assert model_map_value is not None
            assert (
                model_map_value["input_cost_per_token"] == litellm.model_cost[self.SERVED_MODEL]["input_cost_per_token"]
            )
            assert (
                model_map_value["output_cost_per_token"]
                == litellm.model_cost[self.SERVED_MODEL]["output_cost_per_token"]
            )
            assert response_cost == pytest.approx(
                100 * model_map_value["input_cost_per_token"] + 50 * model_map_value["output_cost_per_token"]
            )
        finally:
            self._unregister_models()

    def test_spillover_without_base_model_reports_the_pay_as_you_go_rates_billing_used(self, monkeypatch) -> None:
        self._register_models()
        litellm.model_cost[self.PTU_DEPLOYMENT] = {"litellm_provider": "azure", "mode": "chat"}
        try:
            obj = self._logging_obj(
                dict(self.PTU_MODEL_INFO),
                flag="True",
                litellm_rate=0.0,
                monkeypatch=monkeypatch,
                deployment=self.PTU_DEPLOYMENT,
            )
            response = self._response()
            response._hidden_params["additional_headers"] = {"llm_provider-x-ms-is-spilled-over": "true"}
            response._hidden_params["provider_response_model"] = response.model
            response_cost: Final = obj.response_cost_calculator(result=response)
            response.model = "spill-model-group-alias"

            payload: Final = get_standard_logging_object_payload(
                kwargs={
                    "model": self.SERVED_MODEL,
                    "custom_llm_provider": "azure",
                    "litellm_params": obj.litellm_params,
                    "response_cost": response_cost,
                },
                init_response_obj=response,
                start_time=datetime.datetime.now(),
                end_time=datetime.datetime.now(),
                logging_obj=obj,
                status="success",
            )

            assert response_cost == pytest.approx(self.EXPECTED_SPILL_COST)
            assert payload is not None
            model_map_information: Final = payload["model_map_information"]
            assert model_map_information["model_map_key"] != self.PTU_DEPLOYMENT
            model_map_value: Final = model_map_information["model_map_value"]
            assert model_map_value is not None
            assert response_cost == pytest.approx(
                100 * model_map_value["input_cost_per_token"] + 50 * model_map_value["output_cost_per_token"]
            )
        finally:
            litellm.model_cost.pop(self.PTU_DEPLOYMENT, None)
            self._unregister_models()

    def test_spillover_header_does_not_touch_non_ptu_custom_pricing(self, monkeypatch) -> None:
        self._register_models()
        custom_model_id: Final = "non-ptu-custom-router-model-id"
        litellm.model_cost[custom_model_id] = {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 1e-6,
            "litellm_provider": "azure",
            "mode": "chat",
        }
        try:
            model_info: Final = {"id": custom_model_id, "input_cost_per_token": 1e-6}
            obj = self._logging_obj(model_info, flag="True", litellm_rate=1e-6, monkeypatch=monkeypatch)
            response = self._response()
            response._hidden_params["additional_headers"] = {"llm_provider-x-ms-is-spilled-over": "true"}

            assert obj.response_cost_calculator(result=response) == pytest.approx(150 * 1e-6)
        finally:
            litellm.model_cost.pop(custom_model_id, None)
            self._unregister_models()


def _completed_responses_event(usage: ResponseAPIUsage) -> ResponseCompletedEvent:
    return ResponseCompletedEvent(
        type="response.completed",
        response=ResponsesAPIResponse(
            id="resp-1",
            created_at=1,
            object="response",
            status="completed",
            model="codex-mini-latest",
            output=[],
            usage=usage,
        ),
    )


def _responses_stream_logging_obj() -> LitellmLogging:
    logging_obj = _make_logging_obj(stream=True)
    logging_obj.update_environment_variables(
        model="openai/codex-mini-latest", user="", optional_params={}, litellm_params={"api_base": ""}
    )
    return logging_obj


def test_get_assembled_streaming_response_bills_a_provider_reported_usage_cost():
    """A Responses stream whose completed event carries ``usage.cost`` is billed that number,
    the way an assembled chat stream already is, instead of a price-map estimate."""
    logging_obj = _responses_stream_logging_obj()
    now = datetime.datetime.now()

    assembled = logging_obj._get_assembled_streaming_response(
        result=_completed_responses_event(
            ResponseAPIUsage(input_tokens=12, output_tokens=2, total_tokens=14, cost=0.0042)
        ),
        start_time=now,
        end_time=now,
        is_async=True,
        streaming_chunks=[],
    )

    assert assembled._hidden_params["additional_headers"]["llm_provider-x-litellm-response-cost"] == 0.0042
    assert logging_obj.response_cost_calculator(result=assembled) == 0.0042


@pytest.mark.parametrize("continued_response_id", ["resp_continuedafteracutstream", None])
@pytest.mark.parametrize("client_facing_response_id", ["resp_encryptedidtheclientsaw", None])
def test_sync_success_handler_logs_a_stream_under_the_id_the_client_saw(
    client_facing_response_id, continued_response_id
):
    class Recorder(CustomLogger):
        def __init__(self):
            super().__init__()
            self.logged = []

        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            self.logged.append((response_obj.id, kwargs["standard_logging_object"]["id"]))

    recorder: Final = Recorder()
    logging_obj: Final = _responses_stream_logging_obj()
    logging_obj.dynamic_success_callbacks = [recorder]
    logging_obj.client_facing_response_id = client_facing_response_id
    if continued_response_id is not None:
        logging_obj.record_continued_partial(
            Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2), 0.0, continued_response_id
        )
    now: Final = datetime.datetime.now()

    logging_obj.success_handler(
        result=_completed_responses_event(ResponseAPIUsage(input_tokens=3, output_tokens=2, total_tokens=5)),
        start_time=now,
        end_time=now,
        cache_hit=False,
    )

    expected_id: Final = client_facing_response_id or continued_response_id or "resp-1"
    assert recorder.logged == [(expected_id, expected_id)]


def test_response_cost_calculator_prices_terminal_responses_event_from_its_response():
    logging_obj: Final = _responses_stream_logging_obj()
    inner_response: Final = ResponsesAPIResponse(
        id="resp-priced",
        created_at=1,
        object="response",
        status="completed",
        model="gpt-4o-mini",
        output=[],
        usage=ResponseAPIUsage(input_tokens=1840, output_tokens=412, total_tokens=2252),
    )
    event: Final = ResponseCompletedEvent(type="response.completed", response=inner_response)

    event_cost: Final = logging_obj.response_cost_calculator(result=event)
    inner_cost: Final = logging_obj.response_cost_calculator(result=inner_response)

    assert event_cost is not None and event_cost > 0
    assert event_cost == inner_cost
    assert logging_obj.cost_breakdown["input_cost"] is not None and logging_obj.cost_breakdown["input_cost"] > 0


class TestBudgetReservationBinding:
    """The proxy builds a logging object for every route before calling anything, so a
    logging object seeing the reservation is no promise that a cost callback will settle
    it: the claim belongs to the call wrapper, and this object must leave it unbound."""

    def test_update_environment_variables_leaves_the_reservation_unbound(self, logging_obj):
        reservation: Final = {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False}

        logging_obj.update_environment_variables(
            litellm_params={"metadata": {"user_api_key_budget_reservation": reservation}}, optional_params={}
        )

        assert logging_obj.litellm_params["metadata"]["user_api_key_budget_reservation"] is reservation
        assert reservation["callback_bound"] is False


@pytest.mark.asyncio
async def test_standard_logging_payload_keeps_message_content_when_message_logging_is_on(monkeypatch):
    outbound: Final = asyncio.Queue()
    logs: Final = asyncio.Queue()
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)

    def respond(request: httpx.Request) -> httpx.Response:
        outbound.put_nowait(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-smoke",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "smoke-marker-reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    async def capture(kwargs, response_obj, start_time, end_time):
        logs.put_nowait(kwargs["standard_logging_object"])

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        client: Final = AsyncOpenAI(api_key="transport-only", http_client=http_client)
        await litellm.acompletion(
            model="openai/gpt-5.6",
            api_key="transport-only",
            client=client,
            messages=[{"role": "user", "content": "smoke-marker-request"}],
            success_callback=[capture],
            num_retries=0,
            max_retries=0,
        )
        payload: Final = await asyncio.wait_for(logs.get(), timeout=10)
        request: Final = await asyncio.wait_for(outbound.get(), timeout=10)
        assert outbound.empty()
        assert request["messages"][0]["content"] == "smoke-marker-request"
        assert payload["messages"][0]["content"] == "smoke-marker-request"
        assert payload["response"]["choices"][0]["message"]["content"] == "smoke-marker-reply"


@pytest.mark.asyncio
async def test_standard_logging_payload_redacts_message_content_when_message_logging_is_off(monkeypatch):
    outbound: Final = asyncio.Queue()
    logs: Final = asyncio.Queue()
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)

    def respond(request: httpx.Request) -> httpx.Response:
        outbound.put_nowait(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-smoke",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "smoke-marker-reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    async def capture(kwargs, response_obj, start_time, end_time):
        logs.put_nowait(kwargs["standard_logging_object"])

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        client: Final = AsyncOpenAI(api_key="transport-only", http_client=http_client)
        await litellm.acompletion(
            model="openai/gpt-5.6",
            api_key="transport-only",
            client=client,
            messages=[{"role": "user", "content": "smoke-marker-request"}],
            turn_off_message_logging=True,
            success_callback=[capture],
            num_retries=0,
            max_retries=0,
        )
        payload: Final = await asyncio.wait_for(logs.get(), timeout=10)
        assert outbound.qsize() == 1
        assert "smoke-marker-request" not in json.dumps(payload["messages"])
        assert "smoke-marker-reply" not in json.dumps(payload["response"])
        assert payload["model"]
        assert payload["total_tokens"] == 15


@pytest.mark.asyncio
async def test_async_success_handler_delivers_standard_logging_payload_to_custom_logger():
    events: Final = asyncio.Queue()

    class SuccessRecorder(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            events.put_nowait((kwargs, response_obj))

    recorder: Final = SuccessRecorder()
    logging_obj: Final = LitellmLogging(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "smoke-callback-request"}],
        stream=False,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="smoke-callback-success",
        function_id="smoke-callback-success",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.model_call_details["litellm_params"] = {"metadata": {}, "proxy_server_request": {}}
    result: Final = ModelResponse(
        model="openai/gpt-5.6",
        choices=[
            {"index": 0, "message": {"role": "assistant", "content": "smoke-callback-reply"}, "finish_reason": "stop"}
        ],
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    now: Final = datetime.datetime.now()

    await logging_obj.async_success_handler(result=result, start_time=now, end_time=now, cache_hit=False)

    kwargs, response_obj = await asyncio.wait_for(events.get(), timeout=10)
    assert response_obj is result
    payload: Final = kwargs["standard_logging_object"]
    assert payload["status"] == "success"
    assert payload["model"] == "openai/gpt-5.6"
    assert payload["total_tokens"] == 15
    assert events.empty()


@pytest.mark.asyncio
async def test_async_failure_handler_delivers_failure_payload_to_custom_logger():
    events: Final = asyncio.Queue()

    class FailureRecorder(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            events.put_nowait((kwargs, response_obj))

    recorder: Final = FailureRecorder()
    logging_obj: Final = LitellmLogging(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "smoke-callback-request"}],
        stream=False,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="smoke-callback-failure",
        function_id="smoke-callback-failure",
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.model_call_details["litellm_params"] = {"metadata": {}, "proxy_server_request": {}}
    failure: Final = ValueError("smoke-failure")
    now: Final = datetime.datetime.now()

    await logging_obj.async_failure_handler(exception=failure, traceback_exception="", start_time=now, end_time=now)

    kwargs, response_obj = await asyncio.wait_for(events.get(), timeout=10)
    assert kwargs["exception"] is failure
    payload: Final = kwargs["standard_logging_object"]
    assert payload["status"] == "failure"
    assert "smoke-failure" in payload["error_str"]
    assert payload["model"] == "openai/gpt-5.6"
    assert events.empty()


def test_standard_logging_retries():
    """
    know if a request was retried.
    """
    from litellm.router import Router

    customHandler = CompletionCustomHandler()
    litellm.callbacks = [customHandler]

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "test-api-key",
                },
            }
        ]
    )

    with patch.object(customHandler, "log_failure_event", new=MagicMock()) as mock_client:
        try:
            router.completion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                num_retries=1,
                mock_response="litellm.RateLimitError",
            )
        except litellm.RateLimitError:
            pass

        assert mock_client.call_count == 2
        assert mock_client.call_args_list[0].kwargs["kwargs"]["standard_logging_object"]["trace_id"] is not None
        assert (
            mock_client.call_args_list[0].kwargs["kwargs"]["standard_logging_object"]["trace_id"]
            == mock_client.call_args_list[1].kwargs["kwargs"]["standard_logging_object"]["trace_id"]
        )


def test_responses_completed_event_bills_the_served_service_tier():
    """The served service_tier on response.completed's inner ResponsesAPIResponse
    must reach the cost calculator, so a priority-served stream prices at the
    priority rates instead of the default tier's."""
    logging_obj: Final = LitellmLogging(
        model="openai/gpt-5.1",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="aresponses",
        start_time=time.time(),
        litellm_call_id="resp-served-tier",
        function_id="resp-served-tier",
    )
    logging_obj.update_environment_variables(
        model="openai/gpt-5.1",
        user="",
        optional_params={},
        litellm_params={},
        custom_llm_provider="openai",
    )
    inner: Final = ResponsesAPIResponse(
        id="resp-served-tier",
        created_at=1,
        object="response",
        status="completed",
        model="gpt-5.1",
        output=[],
        usage=ResponseAPIUsage(input_tokens=10, output_tokens=20, total_tokens=30),
        service_tier="priority",
    )
    event: Final = ResponseCompletedEvent(type="response.completed", response=inner)

    cost: Final = logging_obj.response_cost_calculator(result=event)

    billed_response: Final = ModelResponse(
        model="gpt-5.1",
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )
    tier_cost: Final = litellm.completion_cost(
        completion_response=billed_response,
        model="openai/gpt-5.1",
        service_tier="priority",
    )
    default_cost: Final = litellm.completion_cost(
        completion_response=billed_response,
        model="openai/gpt-5.1",
    )

    assert cost == pytest.approx(tier_cost)
    assert cost > default_cost


def _image_logging_obj() -> LitellmLogging:
    logging_obj = LitellmLogging(
        model="gpt-image-2",
        messages="a cat",
        stream=False,
        call_type="aimage_generation",
        start_time=time.time(),
        litellm_call_id="response-headers-test",
        function_id="response-headers-test",
    )
    logging_obj.model_call_details["litellm_params"] = {"metadata": {}}
    logging_obj.optional_params = {}
    return logging_obj


def _image_result_with_headers(request_id: str) -> ImageResponse:
    result = ImageResponse(created=1, data=[])
    result._hidden_params = {"headers": {"x-request-id": request_id}}
    return result


def test_process_hidden_params_surfaces_response_headers_from_the_result():
    logging_obj = _image_logging_obj()

    logging_obj._process_hidden_params_and_response_cost(
        _image_result_with_headers("req_img"), datetime.datetime.now(), datetime.datetime.now()
    )

    assert logging_obj.model_call_details["response_headers"] == {"x-request-id": "req_img"}


def test_process_hidden_params_keeps_handler_set_response_headers():
    logging_obj = _image_logging_obj()
    logging_obj.model_call_details["response_headers"] = {"x-request-id": "from-handler"}

    logging_obj._process_hidden_params_and_response_cost(
        _image_result_with_headers("from-result"), datetime.datetime.now(), datetime.datetime.now()
    )

    assert logging_obj.model_call_details["response_headers"] == {"x-request-id": "from-handler"}


def _assembled_stream_result_with_headers() -> ModelResponse:
    result = _assembled_stream_result()
    result._hidden_params = {"headers": {"x-request-id": "req_stream"}}
    return result


@pytest.mark.asyncio
async def test_async_streaming_success_passes_result_headers_to_callback_kwargs():
    releasing = CustomLogger()
    releasing.async_log_success_event = AsyncMock()
    patcher, logging_obj = _streaming_logging_obj_with_callbacks([releasing])

    with patcher:
        await logging_obj.async_success_handler(result=_assembled_stream_result_with_headers())

    kwargs = releasing.async_log_success_event.await_args.kwargs["kwargs"]
    assert kwargs["response_headers"] == {"x-request-id": "req_stream"}


def test_sync_streaming_success_passes_result_headers_to_callback_kwargs():
    releasing = CustomLogger()
    releasing.log_success_event = MagicMock()
    patcher, logging_obj = _streaming_logging_obj_with_callbacks([releasing])

    with patcher:
        logging_obj.success_handler(result=_assembled_stream_result_with_headers())

    kwargs = releasing.log_success_event.call_args.kwargs["kwargs"]
    assert kwargs["response_headers"] == {"x-request-id": "req_stream"}


def test_extract_response_obj_and_hidden_params_reads_binary_content_hidden_params():
    from litellm.types.llms.openai import HttpxBinaryResponseContent as LiteLLMBinaryResponseContent

    result = LiteLLMBinaryResponseContent(response=httpx.Response(status_code=200, content=b"audio bytes"))
    result._hidden_params = {"headers": {"x-request-id": "req_tts"}}

    response_obj, hidden_params = _extract_response_obj_and_hidden_params(result, None)

    assert hidden_params == {"headers": {"x-request-id": "req_tts"}}
    assert response_obj["object"] == "binary"


def _preserved_thinking_client_turns() -> tuple[list[dict], list[dict]]:
    turn_n = [{"role": "user", "content": "First question"}]
    reply = {
        "role": "assistant",
        "content": "First answer",
        "thinking_blocks": [{"type": "thinking", "thinking": "Working it out.", "signature": "sig-1"}],
    }
    return turn_n, [*turn_n, reply, {"role": "user", "content": "Second question"}]


@pytest.mark.asyncio
async def test_prompt_management_with_unchanged_variables_replays_a_byte_identical_prefix(logging_obj, tmp_path):
    """A prompt template rendered with the same variables on every turn must prepend the
    same messages, or the signed thinking blocks in the history lose their binding."""
    from litellm.integrations.dotprompt.dotprompt_manager import DotpromptManager

    (tmp_path / "greeting.prompt").write_text(
        "---\nmodel: claude-fable-5-1\n---\nSystem: You are a {{persona}}. Answer in one sentence.\n"
    )
    manager = DotpromptManager(prompt_directory=str(tmp_path))
    compiled = [
        await logging_obj.async_get_chat_completion_prompt(
            model="claude-fable-5-1",
            messages=copy.deepcopy(turn),
            non_default_params={},
            prompt_variables={"persona": "pirate"},
            prompt_id="greeting",
            prompt_management_logger=manager,
        )
        for turn in _preserved_thinking_client_turns()
    ]
    (_, messages_n, _), (_, messages_n_plus_one, _) = compiled

    assert json.dumps(messages_n_plus_one[: len(messages_n)], sort_keys=True) == json.dumps(messages_n, sort_keys=True)
    assert messages_n[0] == {"role": "system", "content": "You are a pirate. Answer in one sentence."}
    assert len(messages_n_plus_one) == len(messages_n) + 2


def test_signoz_dispatch_prefers_otel_v2_when_flag_on(monkeypatch):
    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.model.config import ExporterOwner, is_otel_v2_enabled
    from litellm.litellm_core_utils import litellm_logging as logging_module

    logging_module._in_memory_loggers.clear()
    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("SIGNOZ_INGESTION_ENDPOINT", "https://ingest.eu.signoz.cloud:443")
    monkeypatch.setenv("SIGNOZ_INGESTION_KEY", "test-key")
    is_otel_v2_enabled.cache_clear()
    try:
        v2_logger = logging_module._init_custom_logger_compatible_class(
            logging_integration="signoz",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        assert isinstance(v2_logger, OpenTelemetryV2)
        assert v2_logger.callback_name == "signoz"
        spec = next(e for e in v2_logger.config.exporters if e.owner == ExporterOwner.SIGNOZ)
        assert spec.endpoint == "https://ingest.eu.signoz.cloud:443"
        assert spec.headers == "signoz-ingestion-key=test-key"
        again = logging_module._init_custom_logger_compatible_class(
            logging_integration="signoz",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        assert again is v2_logger
    finally:
        logging_module._in_memory_loggers.clear()
        monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
        is_otel_v2_enabled.cache_clear()


def test_signoz_dispatch_keeps_legacy_otel_when_flag_off(monkeypatch):
    from litellm.integrations.opentelemetry import OpenTelemetry
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.litellm_core_utils import litellm_logging as logging_module

    logging_module._in_memory_loggers.clear()
    monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
    monkeypatch.setenv("SIGNOZ_INGESTION_ENDPOINT", "http://signoz-collector.internal:4318")
    monkeypatch.setenv("SIGNOZ_INGESTION_KEY", "legacy-key")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", raising=False)
    is_otel_v2_enabled.cache_clear()
    try:
        legacy = logging_module._init_custom_logger_compatible_class(
            logging_integration="signoz",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        assert isinstance(legacy, OpenTelemetry)
        assert legacy.callback_name == "signoz"
        assert legacy.config.endpoint == "http://signoz-collector.internal:4318/v1/traces"
        assert legacy.config.headers == "signoz-ingestion-key=legacy-key"
        assert "OTEL_EXPORTER_OTLP_TRACES_HEADERS" not in os.environ
        # Same name resolves to the same instance, not a second exporter.
        again = logging_module._init_custom_logger_compatible_class(
            logging_integration="signoz",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        assert again is legacy
    finally:
        logging_module._in_memory_loggers.clear()
        is_otel_v2_enabled.cache_clear()


def test_signoz_dispatch_requires_an_endpoint(monkeypatch):
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.litellm_core_utils import litellm_logging as logging_module

    logging_module._in_memory_loggers.clear()
    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.delenv("SIGNOZ_INGESTION_ENDPOINT", raising=False)
    monkeypatch.delenv("SIGNOZ_INGESTION_KEY", raising=False)
    is_otel_v2_enabled.cache_clear()
    try:
        created = logging_module._init_custom_logger_compatible_class(
            logging_integration="signoz",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        assert created is None
        assert not [cb for cb in logging_module._in_memory_loggers if getattr(cb, "callback_name", None) == "signoz"]
    finally:
        logging_module._in_memory_loggers.clear()
        monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
        is_otel_v2_enabled.cache_clear()


def _lit8679_priced_logging_obj(deployment_id: str, litellm_call_id: str) -> LitellmLogging:
    logging_obj: Final = LitellmLogging(
        model="gpt-5.4-nano",
        messages=[{"role": "user", "content": "Hi"}],
        stream=False,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id=litellm_call_id,
        function_id="fn",
    )
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano",
        user="",
        optional_params={},
        litellm_params={"metadata": {"model_group": "lit8679-group", "model_info": {"id": deployment_id}}},
        custom_llm_provider="openai",
    )
    return logging_obj


def test_uncached_price_recomputes_price_past_a_zero_stamp():
    """A probe for the price a cache-served response would have had ignores the 0.0 stamped on it."""
    deployment_id: Final = "lit8679-uncached-cost-deployment"
    litellm.register_model(
        model_cost={
            deployment_id: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
            }
        },
        persist_across_reloads=False,
    )
    try:
        logging_obj: Final = _lit8679_priced_logging_obj(deployment_id, "lit8679-uncached")
        oracle_logging_obj: Final = _lit8679_priced_logging_obj(deployment_id, "lit8679-oracle")
        cached_response: Final = ModelResponse(
            model="gpt-5.4-nano",
            choices=[litellm.Choices(message=litellm.Message(role="assistant", content="cached"))],
            usage=litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        )
        cached_response._hidden_params = {"cache_hit": True, "cache_key": "lit8679-key", "response_cost": 0.0}
        fresh_response: Final = ModelResponse(
            model="gpt-5.4-nano",
            choices=[litellm.Choices(message=litellm.Message(role="assistant", content="cached"))],
            usage=litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        )

        cost: Final = logging_obj.uncached_price(result=cached_response).cost
        uncached_price: Final = oracle_logging_obj._response_cost_calculator(result=fresh_response)

        assert cost == uncached_price
        assert cost is not None and cost > 0.0
        assert logging_obj.cost_breakdown is None
    finally:
        litellm.model_cost.pop(deployment_id, None)


def test_uncached_price_leaves_no_pricing_state_on_the_call():
    """The uncached price probe leaves no cost breakdown or billed rates behind on the cache-hit call."""
    deployment_id: Final = "lit8679-probe-state-deployment"
    litellm.register_model(
        model_cost={
            deployment_id: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
            }
        },
        persist_across_reloads=False,
    )
    try:
        logging_obj: Final = _lit8679_priced_logging_obj(deployment_id, "lit8679-probe-state")
        cached_response: Final = ModelResponse(
            model="gpt-5.4-nano",
            choices=[litellm.Choices(message=litellm.Message(role="assistant", content="cached"))],
            usage=litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        )
        cached_response._hidden_params = {"cache_hit": True, "cache_key": "lit8679-key", "response_cost": 0.0}
        assert (logging_obj.cost_breakdown, logging_obj.billed_token_rates) == (None, None)

        cost: Final = logging_obj.uncached_price(result=cached_response).cost

        assert cost is not None and cost > 0.0
        assert (logging_obj.cost_breakdown, logging_obj.billed_token_rates) == (None, None)
    finally:
        litellm.model_cost.pop(deployment_id, None)


@pytest.mark.parametrize(
    ("input_cost_per_token", "output_cost_per_token"),
    [(1e-06, 2e-06), (0.0, 0.0)],
    ids=["custom_price", "explicit_zero_price"],
)
def test_standard_logging_payload_reports_the_deployment_entry_the_request_was_billed_from(
    input_cost_per_token: float, output_cost_per_token: float
):
    """A deployment with its own price keeps the catalog model as model_map_key but is logged at its own rates."""
    deployment_id: Final = "lit9660-priced-deployment"
    deployment_model_info: Final = {
        "id": deployment_id,
        "input_cost_per_token": input_cost_per_token,
        "output_cost_per_token": output_cost_per_token,
    }
    litellm.register_model(
        model_cost={
            deployment_id: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": input_cost_per_token,
                "output_cost_per_token": output_cost_per_token,
            }
        },
        persist_across_reloads=False,
    )
    try:
        logging_obj: Final = LitellmLogging(
            model="gpt-5.4-nano",
            messages=[{"role": "user", "content": "Hi"}],
            stream=False,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="lit9660",
            function_id="fn",
        )
        litellm_params: Final = {
            "metadata": {
                "model_group": "lit9660-group",
                "deployment": "openai/gpt-5.4-nano",
                "model_info": deployment_model_info,
            }
        }
        logging_obj.update_environment_variables(
            model="gpt-5.4-nano",
            user="",
            optional_params={},
            litellm_params=litellm_params,
            custom_llm_provider="openai",
        )
        response: Final = ModelResponse(
            model="gpt-5.4-nano",
            choices=[litellm.Choices(message=litellm.Message(role="assistant", content="hi"))],
            usage=litellm.Usage(prompt_tokens=10, completion_tokens=6, total_tokens=16),
        )

        response_cost: Final = logging_obj.response_cost_calculator(result=response)
        payload: Final = get_standard_logging_object_payload(
            kwargs={
                "model": "gpt-5.4-nano",
                "custom_llm_provider": "openai",
                "litellm_params": litellm_params,
                "response_cost": response_cost,
            },
            init_response_obj=response,
            start_time=datetime.datetime.now(),
            end_time=datetime.datetime.now(),
            logging_obj=logging_obj,
            status="success",
        )

        assert response_cost == 10 * input_cost_per_token + 6 * output_cost_per_token
        assert payload is not None
        assert payload["model_map_information"] == {
            "model_map_key": "openai/gpt-5.4-nano",
            "model_map_value": litellm.utils.get_model_info_for_call(f"openai/{deployment_id}", "openai", None, None),
        }
        model_map_value: Final = payload["model_map_information"]["model_map_value"]
        assert model_map_value is not None
        assert (model_map_value["input_cost_per_token"], model_map_value["output_cost_per_token"]) == (
            input_cost_per_token,
            output_cost_per_token,
        )
    finally:
        litellm.model_cost.pop(deployment_id, None)


def _assert_zeroed_copy(hit_breakdown: CostBreakdown | None, fresh_breakdown: CostBreakdown) -> None:
    basis_and_rates: Final = ("service_tier", "data_residency", "vertex_location", "discount_percent", "margin_percent")
    assert hit_breakdown is not None and hit_breakdown.keys() == fresh_breakdown.keys()
    assert all(hit_breakdown[key] == fresh_breakdown[key] for key in basis_and_rates if key in hit_breakdown)
    assert all(value == 0.0 for key, value in hit_breakdown.items() if key not in basis_and_rates)


def test_payload_saved_cache_cost_keeps_uncached_price_when_result_stamped_zero():
    """A cache-hit payload still reports what the call would have cost, not the 0.0 stamped on the served response."""
    deployment_id: Final = "lit8679-saved-cost-deployment"
    litellm.register_model(
        model_cost={
            deployment_id: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
            }
        },
        persist_across_reloads=False,
    )
    try:
        logging_obj: Final = _lit8679_priced_logging_obj(deployment_id, "lit8679-payload")
        oracle_logging_obj: Final = _lit8679_priced_logging_obj(deployment_id, "lit8679-payload-oracle")
        response: Final = ModelResponse(
            model="gpt-5.4-nano",
            choices=[litellm.Choices(message=litellm.Message(role="assistant", content="cached"))],
            usage=litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        )
        response._hidden_params = {"cache_hit": True, "cache_key": "lit8679-key", "response_cost": 0.0}
        fresh_response: Final = ModelResponse(
            model="gpt-5.4-nano",
            choices=[litellm.Choices(message=litellm.Message(role="assistant", content="cached"))],
            usage=litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        )
        logging_obj.model_call_details["cache_hit"] = True
        now: Final = datetime.datetime.now()
        payload: Final = get_standard_logging_object_payload(
            kwargs={
                "model": "gpt-5.4-nano",
                "messages": [],
                "cache_hit": True,
                "litellm_params": logging_obj.litellm_params,
            },
            init_response_obj=response,
            start_time=now,
            end_time=now,
            logging_obj=logging_obj,
            status="success",
        )
        uncached_price: Final = oracle_logging_obj._response_cost_calculator(result=fresh_response)

        assert payload is not None
        assert payload["saved_cache_cost"] == uncached_price
        assert payload["saved_cache_cost"] > 0.0
        assert payload["response_cost"] == 0.0
        assert logging_obj.cost_breakdown is None
        assert oracle_logging_obj.cost_breakdown is not None
        _assert_zeroed_copy(payload["cost_breakdown"], oracle_logging_obj.cost_breakdown)
    finally:
        litellm.model_cost.pop(deployment_id, None)


def test_cache_hit_payload_reports_zero_cost_though_the_call_priced_the_response_as_fresh():
    """The proxy prices a /v1/messages body for its cost header before the success callback learns it was a cache
    hit, and a replayed stream's assembled response carries its original price, so the call holds full-price numbers
    that the hit's payload must not export."""
    deployment_id: Final = "lit8679-stale-breakdown-deployment"
    litellm.register_model(
        model_cost={
            deployment_id: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
            }
        },
        persist_across_reloads=False,
    )
    try:
        logging_obj: Final = _lit8679_priced_logging_obj(deployment_id, "lit8679-stale-breakdown")
        response: Final = ModelResponse(
            model="gpt-5.4-nano",
            choices=[litellm.Choices(message=litellm.Message(role="assistant", content="cached"))],
            usage=litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        )
        header_price: Final = logging_obj.response_cost_calculator(result=response)
        response._hidden_params["response_cost"] = header_price
        logging_obj.model_call_details["cache_hit"] = True
        now: Final = datetime.datetime.now()
        payload: Final = get_standard_logging_object_payload(
            kwargs={
                "model": "gpt-5.4-nano",
                "messages": [],
                "cache_hit": True,
                "response_cost": 0.0,
                "litellm_params": logging_obj.litellm_params,
            },
            init_response_obj=response,
            start_time=now,
            end_time=now,
            logging_obj=logging_obj,
            status="success",
        )

        assert header_price is not None and header_price > 0.0
        assert logging_obj.cost_breakdown is not None
        assert payload is not None
        assert payload["response_cost"] == 0.0
        assert payload["hidden_params"]["response_cost"] == 0.0
        _assert_zeroed_copy(payload["cost_breakdown"], logging_obj.cost_breakdown)
        assert payload["saved_cache_cost"] == header_price
    finally:
        litellm.model_cost.pop(deployment_id, None)


def test_uncached_price_leaves_no_failure_debug_info_for_unpriced_model():
    """A probe that cannot price the model returns None without stamping the pricing failure on the cache-hit call."""
    logging_obj: Final = LitellmLogging(
        model="lit8679-model-with-no-price",
        messages=[{"role": "user", "content": "Hi"}],
        stream=False,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="lit8679-unpriced-probe",
        function_id="fn",
    )
    logging_obj.update_environment_variables(
        model="lit8679-model-with-no-price",
        user="",
        optional_params={},
        litellm_params={"metadata": {}},
        custom_llm_provider="openai",
    )
    cached_response: Final = ModelResponse(
        model="lit8679-model-with-no-price",
        choices=[litellm.Choices(message=litellm.Message(role="assistant", content="cached"))],
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )
    cached_response._hidden_params = {"cache_hit": True, "cache_key": "lit8679-key", "response_cost": 0.0}
    assert "response_cost_failure_debug_information" not in logging_obj.model_call_details

    cost: Final = logging_obj.uncached_price(result=cached_response).cost

    assert cost is None
    assert "response_cost_failure_debug_information" not in logging_obj.model_call_details


PR44187_PRICED_MODEL: Final = "lit44187-priced-model"
PR44187_INPUT_COST: Final = 1e-6
PR44187_OUTPUT_COST: Final = 2e-6
PR44187_START_TIME: Final = datetime.datetime(2026, 10, 20)


@pytest.fixture
def pr44187_priced_model() -> Iterator[str]:
    litellm.register_model(
        model_cost={
            PR44187_PRICED_MODEL: {
                "input_cost_per_token": PR44187_INPUT_COST,
                "output_cost_per_token": PR44187_OUTPUT_COST,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        },
        persist_across_reloads=False,
    )
    try:
        yield PR44187_PRICED_MODEL
    finally:
        litellm.model_cost.pop(PR44187_PRICED_MODEL, None)


def _pr44187_logging_obj(model: str) -> LitellmLogging:
    logging_obj: Final = LitellmLogging(
        model=model,
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
        call_type="completion",
        start_time=PR44187_START_TIME,
        litellm_call_id="lit44187-late-priced-stream",
        function_id="fn",
    )
    logging_obj.update_environment_variables(
        model=model, user="", optional_params={}, litellm_params={"metadata": {}}, custom_llm_provider="openai"
    )
    return logging_obj


def _pr44187_response(model: str) -> ModelResponse:
    return ModelResponse(
        model=model,
        choices=[litellm.Choices(message=litellm.Message(role="assistant", content="hello"))],
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )


def test_a_later_successful_price_clears_an_earlier_price_failure(pr44187_priced_model: str):
    logging_obj: Final = _pr44187_logging_obj("openai/lit44187-deployment-name")
    stream_start_cost: Final = logging_obj.response_cost_calculator(
        result=_pr44187_response("lit44187-deployment-name"), litellm_model_name="openai/lit44187-deployment-name"
    )
    assert stream_start_cost is None
    assert logging_obj.model_call_details["response_cost_failure_debug_information"] is not None

    final_cost: Final = logging_obj.response_cost_calculator(
        result=_pr44187_response(pr44187_priced_model), litellm_model_name=pr44187_priced_model
    )

    assert final_cost == pytest.approx(10 * PR44187_INPUT_COST + 20 * PR44187_OUTPUT_COST)
    assert logging_obj.model_call_details.get("response_cost_failure_debug_information") is None


@pytest.mark.parametrize("uncached_model_is_priced", [True, False], ids=["uncached-priced", "uncached-unpriced"])
def test_uncached_price_keeps_an_earlier_price_failure(pr44187_priced_model: str, uncached_model_is_priced: bool):
    uncached_model: Final = pr44187_priced_model if uncached_model_is_priced else "lit44187-other-unpriced-model"
    logging_obj: Final = _pr44187_logging_obj(uncached_model)
    logging_obj.response_cost_calculator(
        result=_pr44187_response("lit44187-deployment-name"), litellm_model_name="openai/lit44187-deployment-name"
    )
    earlier_failure: Final = logging_obj.model_call_details["response_cost_failure_debug_information"]
    assert earlier_failure is not None

    uncached: Final = logging_obj.uncached_price(result=_pr44187_response(uncached_model))

    assert (uncached.cost is not None) is uncached_model_is_priced
    assert logging_obj.model_call_details["response_cost_failure_debug_information"] == earlier_failure


def test_enterprise_alerting_loggers_resolves_real_classes():
    from litellm_enterprise.enterprise_callbacks.pagerduty.pagerduty import PagerDutyAlerting
    from litellm_enterprise.enterprise_callbacks.send_emails.resend_email import ResendEmailLogger
    from litellm_enterprise.enterprise_callbacks.send_emails.sendgrid_email import SendGridEmailLogger
    from litellm_enterprise.enterprise_callbacks.send_emails.smtp_email import SMTPEmailLogger

    from litellm.litellm_core_utils import litellm_logging as logging_module

    logging_module._enterprise_alerting_loggers.cache_clear()
    try:
        loggers = logging_module._enterprise_alerting_loggers()
        assert loggers.pagerduty is PagerDutyAlerting
        assert loggers.resend_email is ResendEmailLogger
        assert loggers.sendgrid_email is SendGridEmailLogger
        assert loggers.smtp_email is SMTPEmailLogger
    finally:
        logging_module._enterprise_alerting_loggers.cache_clear()


def test_enterprise_alerting_loggers_falls_back_without_disabling_callback_controls(
    monkeypatch,
):
    from litellm_enterprise.enterprise_callbacks.callback_controls import (
        EnterpriseCallbackControls,
    )

    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils import litellm_logging as logging_module

    class BlockPagerDutyFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Sequence[str] | None = None,
            target: ModuleType | None = None,
        ) -> ModuleSpec | None:
            if fullname == "litellm_enterprise.enterprise_callbacks.pagerduty.pagerduty":
                raise ImportError("blocked pagerduty import")
            return None

    module_prefixes: Final = (
        "litellm_enterprise.enterprise_callbacks.pagerduty",
        "litellm_enterprise.enterprise_callbacks.send_emails",
    )
    logging_module._enterprise_alerting_loggers.cache_clear()
    for module_name in tuple(sys.modules):
        if any(module_name == prefix or module_name.startswith(f"{prefix}.") for prefix in module_prefixes):
            monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [BlockPagerDutyFinder(), *sys.meta_path])

    try:
        loggers = logging_module._enterprise_alerting_loggers()
        assert loggers.pagerduty is CustomLogger
        assert loggers.resend_email is CustomLogger
        assert loggers.sendgrid_email is CustomLogger
        assert loggers.smtp_email is CustomLogger
        assert logging_module.EnterpriseCallbackControls is EnterpriseCallbackControls
    finally:
        logging_module._enterprise_alerting_loggers.cache_clear()


@pytest.mark.parametrize("integration", ("smtp_email", "resend_email", "sendgrid_email"))
def test_init_email_alerting_logger_reuses_instance(
    integration: Literal["smtp_email", "resend_email", "sendgrid_email"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm_enterprise.enterprise_callbacks.send_emails.resend_email import ResendEmailLogger
    from litellm_enterprise.enterprise_callbacks.send_emails.sendgrid_email import SendGridEmailLogger
    from litellm_enterprise.enterprise_callbacks.send_emails.smtp_email import SMTPEmailLogger

    from litellm.litellm_core_utils import litellm_logging as logging_module

    logger_class: Final = (
        SMTPEmailLogger
        if integration == "smtp_email"
        else ResendEmailLogger
        if integration == "resend_email"
        else SendGridEmailLogger
    )
    monkeypatch.setenv("RESEND_API_KEY", "test-resend-key")
    monkeypatch.setenv("SENDGRID_API_KEY", "test-sendgrid-key")
    logging_module._in_memory_loggers.clear()
    try:
        logger = logging_module._init_custom_logger_compatible_class(
            logging_integration=integration,
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={},
        )
        assert isinstance(logger, logger_class)
        assert (
            logging_module._init_custom_logger_compatible_class(
                logging_integration=integration,
                internal_usage_cache=None,
                llm_router=None,
                custom_logger_init_args={},
            )
            is logger
        )
        assert logging_module.get_custom_logger_compatible_class(integration) is logger
    finally:
        logging_module._in_memory_loggers.clear()


def test_init_pagerduty_logger_reuses_instance(monkeypatch):
    from litellm_enterprise.enterprise_callbacks.pagerduty.pagerduty import PagerDutyAlerting

    from litellm.litellm_core_utils import litellm_logging as logging_module
    from litellm.types.integrations.pagerduty import AlertingConfig

    monkeypatch.setenv("PAGERDUTY_API_KEY", "test-pagerduty-key")
    logging_module._in_memory_loggers.clear()
    try:
        logger = logging_module._init_custom_logger_compatible_class(
            logging_integration="pagerduty",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args={
                "alerting_args": AlertingConfig(
                    failure_threshold=1,
                    failure_threshold_window_seconds=10,
                )
            },
        )
        assert isinstance(logger, PagerDutyAlerting)
        assert (
            logging_module._init_custom_logger_compatible_class(
                logging_integration="pagerduty",
                internal_usage_cache=None,
                llm_router=None,
                custom_logger_init_args={
                    "alerting_args": AlertingConfig(
                        failure_threshold=1,
                        failure_threshold_window_seconds=10,
                    )
                },
            )
            is logger
        )
        assert logging_module.get_custom_logger_compatible_class("pagerduty") is logger
    finally:
        logging_module._in_memory_loggers.clear()


@pytest.mark.parametrize("integration", ("smtp_email", "pagerduty", "resend_email", "sendgrid_email"))
def test_get_custom_logger_compatible_class_does_not_match_generic_api_logger(
    integration: Literal["smtp_email", "pagerduty", "resend_email", "sendgrid_email"],
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.integrations.generic_api.generic_api_callback import GenericAPILogger
    from litellm.litellm_core_utils import litellm_logging as logging_module

    monkeypatch.setenv("GENERIC_LOGGER_ENDPOINT", "https://generic-logger.test")
    logging_module._in_memory_loggers.clear()
    try:
        with patch("asyncio.create_task", side_effect=lambda coro: coro.close()):
            logging_module._in_memory_loggers.append(GenericAPILogger())
        assert logging_module.get_custom_logger_compatible_class(integration) is None
    finally:
        logging_module._in_memory_loggers.clear()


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
        except Exception:
            pass
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "response_obj,expected_values",
    [
        # Test None input
        (None, (0, 0, 0)),
        # Test empty dict
        ({}, (0, 0, 0)),
        # Test valid usage dict
        (
            {
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                }
            },
            (10, 20, 30),
        ),
        # Test with litellm.Usage object
        (
            {"usage": Usage(prompt_tokens=15, completion_tokens=25, total_tokens=40)},
            (15, 25, 40),
        ),
        # Test invalid usage type
        ({"usage": "invalid"}, (0, 0, 0)),
        # Test None usage
        ({"usage": None}, (0, 0, 0)),
    ],
)
def test_get_usage(response_obj, expected_values):
    """
    Make sure values returned from get_usage are always integers
    """

    usage = StandardLoggingPayloadSetup.get_usage_from_response_obj(response_obj)

    # Check types
    assert isinstance(usage.prompt_tokens, int)
    assert isinstance(usage.completion_tokens, int)
    assert isinstance(usage.total_tokens, int)

    # Check values
    assert usage.prompt_tokens == expected_values[0]
    assert usage.completion_tokens == expected_values[1]
    assert usage.total_tokens == expected_values[2]


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_usage_from_image_generation_response():
    """
    Test that image generation usage (with input_tokens/output_tokens format)
    is correctly transformed to standard usage format with image_tokens preserved.

    Note: get_usage_from_response_obj() is used by multiple endpoints including
    /images/generations and Response API (/responses), both of which use the
    input_tokens/output_tokens format instead of prompt_tokens/completion_tokens.

    This tests the fix for the bug where image_tokens were being lost during
    spend log creation for /images/generations endpoint.
    """
    # Simulating image generation response usage from OpenAI
    response_obj = {
        "usage": {
            "input_tokens": 13,
            "output_tokens": 372,
            "total_tokens": 385,
            "input_tokens_details": {
                "image_tokens": 0,
                "text_tokens": 13,
            },
            "output_tokens_details": {
                "image_tokens": 272,
                "text_tokens": 100,
            },
        }
    }

    usage = StandardLoggingPayloadSetup.get_usage_from_response_obj(response_obj)

    # Check basic token counts are mapped correctly
    assert usage.prompt_tokens == 13
    assert usage.completion_tokens == 372
    assert usage.total_tokens == 385

    # Check that prompt_tokens_details contains image_tokens and text_tokens
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.image_tokens == 0
    assert usage.prompt_tokens_details.text_tokens == 13

    # Check that completion_tokens_details contains image_tokens and text_tokens
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.image_tokens == 272
    assert usage.completion_tokens_details.text_tokens == 100


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_additional_headers():
    additional_headers = {
        "x-ratelimit-limit-requests": "2000",
        "x-ratelimit-remaining-requests": "1999",
        "x-ratelimit-limit-tokens": "160000",
        "x-ratelimit-remaining-tokens": "160000",
        "llm_provider-date": "Tue, 29 Oct 2024 23:57:37 GMT",
        "llm_provider-content-type": "application/json",
        "llm_provider-transfer-encoding": "chunked",
        "llm_provider-connection": "keep-alive",
        "llm_provider-anthropic-ratelimit-requests-limit": "2000",
        "llm_provider-anthropic-ratelimit-requests-remaining": "1999",
        "llm_provider-anthropic-ratelimit-requests-reset": "2024-10-29T23:57:40Z",
        "llm_provider-anthropic-ratelimit-tokens-limit": "160000",
        "llm_provider-anthropic-ratelimit-tokens-remaining": "160000",
        "llm_provider-anthropic-ratelimit-tokens-reset": "2024-10-29T23:57:36Z",
        "llm_provider-request-id": "req_01F6CycZZPSHKRCCctcS1Vto",
        "llm_provider-via": "1.1 google",
        "llm_provider-cf-cache-status": "DYNAMIC",
        "llm_provider-x-robots-tag": "none",
        "llm_provider-server": "cloudflare",
        "llm_provider-cf-ray": "8da71bdbc9b57abb-SJC",
        "llm_provider-content-encoding": "gzip",
        "llm_provider-x-ratelimit-limit-requests": "2000",
        "llm_provider-x-ratelimit-remaining-requests": "1999",
        "llm_provider-x-ratelimit-limit-tokens": "160000",
        "llm_provider-x-ratelimit-remaining-tokens": "160000",
    }
    additional_logging_headers = StandardLoggingPayloadSetup.get_additional_headers(additional_headers)
    # Typed rate-limit fields are coerced to int
    assert additional_logging_headers is not None
    assert additional_logging_headers.get("x_ratelimit_limit_requests") == 2000
    assert additional_logging_headers.get("x_ratelimit_remaining_requests") == 1999
    assert additional_logging_headers.get("x_ratelimit_limit_tokens") == 160000
    assert additional_logging_headers.get("x_ratelimit_remaining_tokens") == 160000
    # Provider-specific headers are preserved verbatim (not dropped)
    assert additional_logging_headers.get("llm_provider-request-id") == "req_01F6CycZZPSHKRCCctcS1Vto"
    assert additional_logging_headers.get("llm_provider-anthropic-ratelimit-requests-reset") == "2024-10-29T23:57:40Z"


def all_fields_present(standard_logging_metadata: StandardLoggingMetadata):
    for field in StandardLoggingMetadata.__required_keys__:
        assert field in standard_logging_metadata


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "metadata_key, metadata_value",
    [
        ("user_api_key_alias", "test_alias"),
        ("user_api_key_hash", "test_hash"),
        ("user_api_key_team_id", "test_team_id"),
        ("user_api_key_user_id", "test_user_id"),
        ("user_api_key_team_alias", "test_team_alias"),
        ("user_api_key_spend", 10.50),
        ("spend_logs_metadata", {"key": "value"}),
        ("requester_ip_address", "127.0.0.1"),
        ("requester_metadata", {"user_agent": "test_agent"}),
    ],
)
def test_get_standard_logging_metadata(metadata_key, metadata_value):
    """
    Test that the get_standard_logging_metadata function correctly sets the metadata fields.
    All fields in StandardLoggingMetadata should ALWAYS be present.
    """
    metadata = {metadata_key: metadata_value}
    standard_logging_metadata = StandardLoggingPayloadSetup.get_standard_logging_metadata(metadata)

    print("standard_logging_metadata", standard_logging_metadata)

    # Assert that all fields in StandardLoggingMetadata are present
    all_fields_present(standard_logging_metadata)

    # Assert that the specific metadata field is set correctly
    assert standard_logging_metadata[metadata_key] == metadata_value


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_module_level_get_standard_logging_metadata_drops_only_a_caller_sent_silent_experiment_flag():
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_metadata

    caller_metadata: Final = {
        "is_silent_experiment": True,
        "user_api_key_alias": "alias",
        "usage_object": {"total_tokens": 3},
        "used_client_oauth_token": True,
        "kubernetes_pod_routing": {"pod": "a"},
    }

    result = get_standard_logging_metadata(caller_metadata)

    assert "is_silent_experiment" not in result
    assert {key: result[key] for key in caller_metadata.keys() - {"is_silent_experiment"}} == {
        key: value for key, value in caller_metadata.items() if key != "is_silent_experiment"
    }


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_standard_logging_metadata_user_api_key_hash():
    valid_hash = "a" * 64  # 64 character string
    metadata = {"user_api_key": valid_hash}
    result = StandardLoggingPayloadSetup.get_standard_logging_metadata(metadata)
    assert result["user_api_key_hash"] == valid_hash


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_standard_logging_metadata_invalid_user_api_key():
    invalid_hash = "not_a_valid_hash"
    metadata = {"user_api_key": invalid_hash}
    result = StandardLoggingPayloadSetup.get_standard_logging_metadata(metadata)
    all_fields_present(result)
    assert result["user_api_key_hash"] is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_standard_logging_metadata_non_string_user_api_key():
    """Non-string user_api_key should not be set as user_api_key_hash."""
    metadata = {"user_api_key": 12345}
    result = StandardLoggingPayloadSetup.get_standard_logging_metadata(metadata)
    all_fields_present(result)
    assert result["user_api_key_hash"] is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_standard_logging_metadata_none_user_api_key():
    """None user_api_key should not be set as user_api_key_hash."""
    metadata = {"user_api_key": None}
    result = StandardLoggingPayloadSetup.get_standard_logging_metadata(metadata)
    all_fields_present(result)
    assert result["user_api_key_hash"] is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_standard_logging_metadata_invalid_keys():
    metadata = {
        "user_api_key_alias": "test_alias",
        "invalid_key": "should_be_ignored",
        "another_invalid_key": 123,
    }
    result = StandardLoggingPayloadSetup.get_standard_logging_metadata(metadata)
    all_fields_present(result)
    assert result["user_api_key_alias"] == "test_alias"
    assert "invalid_key" not in result
    assert "another_invalid_key" not in result


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_cleanup_timestamps():
    """Test cleanup_timestamps with different input types"""
    # Test with datetime objects
    now = dt_object.now()
    start = now
    end = now
    completion = now

    result = StandardLoggingPayloadSetup.cleanup_timestamps(start, end, completion)

    assert all(isinstance(x, float) for x in result)
    assert len(result) == 3

    # Test with float timestamps
    start_float = time.time()
    end_float = start_float + 1
    completion_float = end_float

    result = StandardLoggingPayloadSetup.cleanup_timestamps(start_float, end_float, completion_float)

    assert all(isinstance(x, float) for x in result)
    assert result[0] == start_float
    assert result[1] == end_float
    assert result[2] == completion_float

    # Test with mixed types
    result = StandardLoggingPayloadSetup.cleanup_timestamps(start_float, end, completion_float)
    assert all(isinstance(x, float) for x in result)

    # Test invalid input
    with pytest.raises(ValueError, match="start_time is required, got=invalid of type <class 'str'>"):
        StandardLoggingPayloadSetup.cleanup_timestamps("invalid", end_float, completion_float)


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_model_cost_information():
    """Test get_model_cost_information with different inputs"""
    # Test with None values
    result = StandardLoggingPayloadSetup.get_model_cost_information(
        base_model=None,
        custom_pricing=None,
        custom_llm_provider=None,
        init_response_obj={},
    )
    assert result["model_map_key"] == ""
    assert result["model_map_value"] is None  # this was not found in model cost map
    # assert all fields in StandardLoggingModelInformation are present
    assert all(field in result for field in StandardLoggingModelInformation.__annotations__)

    # Test with valid model
    result = StandardLoggingPayloadSetup.get_model_cost_information(
        base_model="gpt-5-mini",
        custom_pricing=False,
        custom_llm_provider="openai",
        init_response_obj={},
    )
    litellm_info_gpt_3_5_turbo_model_map_value = litellm.get_model_info(
        model="gpt-5-mini", custom_llm_provider="openai"
    )
    print("result", result)
    assert result["model_map_key"] == "gpt-5-mini"
    assert result["model_map_value"] is not None
    assert result["model_map_value"] == litellm_info_gpt_3_5_turbo_model_map_value
    # assert all fields in StandardLoggingModelInformation are present
    assert all(field in result for field in StandardLoggingModelInformation.__annotations__)


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_model_cost_information_custom_pricing_uses_base_model():
    result = StandardLoggingPayloadSetup.get_model_cost_information(
        base_model="bedrock/invoke/global.anthropic.claude-opus-4-6-v1",
        custom_pricing=True,
        custom_llm_provider="bedrock",
        init_response_obj={"model": "invoke_test_claude"},
    )
    assert result["model_map_value"] is not None
    assert result["model_map_key"] != "invoke_test_claude"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_model_cost_information_reports_the_deployment_prices_when_its_id_is_a_catalog_model_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = "model-used-as-id"
    catalog_row: Final = {"litellm_provider": "mistral", "mode": "chat", "input_cost_per_token": 5e-6}
    monkeypatch.setitem(litellm.model_cost, f"mistral/{model}", catalog_row)
    monkeypatch.setitem(litellm.model_cost, model, {"mode": "chat", "input_cost_per_token": 2e-3})

    result: Final = StandardLoggingPayloadSetup.get_model_cost_information(
        base_model=None,
        custom_pricing=True,
        custom_llm_provider="mistral",
        init_response_obj=ModelResponse(model=model, choices=[]),
        router_model_id=model,
    )

    assert result["model_map_value"] is not None
    assert result["model_map_value"]["key"] == model
    assert result["model_map_value"]["input_cost_per_token"] == 2e-3


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_model_cost_information_maps_requested_model_when_response_names_an_unmapped_display_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested_model: Final = "fireworks_ai/accounts/fireworks/models/sol-display-test"
    monkeypatch.setitem(
        litellm.model_cost,
        requested_model,
        {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 7e-6,
        },
    )
    response: Final = ModelResponse(model="Sol Display Max", choices=[])
    response._hidden_params["provider_response_model"] = "Sol Display Max"
    response._hidden_params["litellm_model_name"] = requested_model

    result: Final = StandardLoggingPayloadSetup.get_model_cost_information(
        base_model=None, custom_pricing=False, custom_llm_provider="fireworks_ai", init_response_obj=response
    )

    assert result["model_map_key"] == requested_model
    assert result["model_map_value"] is not None
    assert (
        result["model_map_value"]["input_cost_per_token"] == litellm.model_cost[requested_model]["input_cost_per_token"]
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_model_cost_information_keeps_a_priced_response_model_that_echoes_without_its_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served_row: Final = {
        "litellm_provider": "mistral",
        "mode": "chat",
        "input_cost_per_token": 2e-6,
        "output_cost_per_token": 5e-6,
    }
    requested_row: Final = {
        "litellm_provider": "mistral",
        "mode": "chat",
        "input_cost_per_token": 9e-6,
        "output_cost_per_token": 9e-6,
    }
    monkeypatch.setitem(litellm.model_cost, "mistral/sol-snapshot-test", served_row)
    monkeypatch.setitem(litellm.model_cost, "mistral/sol-alias-test", requested_row)
    response: Final = ModelResponse(model="sol-snapshot-test", choices=[])
    response._hidden_params["litellm_model_name"] = "mistral/sol-alias-test"

    result: Final = StandardLoggingPayloadSetup.get_model_cost_information(
        base_model=None, custom_pricing=False, custom_llm_provider="mistral", init_response_obj=response
    )

    assert result["model_map_key"] == "sol-snapshot-test"
    assert result["model_map_value"] is not None
    assert result["model_map_value"]["input_cost_per_token"] == served_row["input_cost_per_token"]


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_model_cost_information_reports_deployment_prices_declared_under_another_provider() -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "cross-provider-priced",
                "litellm_params": {
                    "model": "anthropic/deepseek-v4-flash",
                    "api_base": "https://example.invalid",
                    "api_key": "<API_KEY>",
                    "input_cost_per_token": 2.1e-6,
                    "output_cost_per_token": 8.4e-6,
                },
                "model_info": {"litellm_provider": "deepseek"},
            },
        ]
    )

    result: Final = StandardLoggingPayloadSetup.get_model_cost_information(
        base_model=None,
        custom_pricing=True,
        custom_llm_provider="anthropic",
        init_response_obj=ModelResponse(model="deepseek-v4-flash", choices=[]),
        router_model_id=router.registry().all()[0]["model_info"]["id"],
    )

    assert result["model_map_value"] is not None
    assert result["model_map_value"]["input_cost_per_token"] == 2.1e-6
    assert result["model_map_value"]["output_cost_per_token"] == 8.4e-6


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_standard_logging_payload_uses_deployment_when_no_base_model():
    """metadata["deployment"] is used for cost-map lookup when base_model is not set."""
    from datetime import datetime as datetime_standard_logging

    from litellm.litellm_core_utils.litellm_logging import (
        Logging,
        get_standard_logging_object_payload,
    )

    logging_obj = Logging(
        model="invoke_test_claude",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime_standard_logging.now(),
        litellm_call_id="test-deploy-fallback",
        function_id="test-fn",
    )

    kwargs = {
        "model": "invoke_test_claude",
        "messages": [{"role": "user", "content": "hi"}],
        "custom_llm_provider": "bedrock",
        "litellm_params": {
            "metadata": {
                "deployment": "bedrock/invoke/global.anthropic.claude-opus-4-6-v1",
            },
        },
    }
    mock_response = {
        "id": "chatcmpl-deploy-test",
        "object": "chat.completion",
        "model": "invoke_test_claude",
        "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
    }

    payload = get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj=mock_response,
        start_time=datetime_standard_logging.now(),
        end_time=datetime_standard_logging.now(),
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["model_map_information"]["model_map_value"] is not None
    assert payload["model_map_information"]["model_map_key"] != "invoke_test_claude"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_hidden_params():
    """Test get_hidden_params with different inputs"""
    # Test with None
    result = StandardLoggingPayloadSetup.get_hidden_params(None)
    assert result["model_id"] is None
    assert result["cache_key"] is None
    assert result["api_base"] is None
    assert result["response_cost"] is None
    assert result["additional_headers"] is None
    assert result.get("upstream_provider") is None

    # assert all fields in StandardLoggingHiddenParams are present
    assert all(
        field in result
        for field in StandardLoggingHiddenParams.__annotations__
        if field not in {"upstream_provider", "provider_response_id"}
    )

    # Test with valid params
    hidden_params = {
        "model_id": "test-model",
        "cache_key": "test-cache",
        "api_base": "https://api.test.com",
        "response_cost": 0.001,
        "upstream_provider": "serving-site-a",
        "additional_headers": {
            "x-ratelimit-limit-requests": "2000",
            "x-ratelimit-remaining-requests": "1999",
        },
    }
    result = StandardLoggingPayloadSetup.get_hidden_params(hidden_params)
    assert result["model_id"] == "test-model"
    assert result["cache_key"] == "test-cache"
    assert result["api_base"] == "https://api.test.com"
    assert result["response_cost"] == 0.001
    assert result["additional_headers"] is not None
    assert result["additional_headers"]["x_ratelimit_limit_requests"] == 2000
    assert result.get("upstream_provider") == "serving-site-a"
    # assert all fields in StandardLoggingHiddenParams are present
    assert all(
        field in result
        for field in StandardLoggingHiddenParams.__annotations__
        if field not in {"upstream_provider", "provider_response_id"}
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_final_response_obj():
    """Test get_final_response_obj with different input types and redaction scenarios"""
    # Test with direct response_obj
    response_obj = {"choices": [{"message": {"content": "test content"}}]}
    result = StandardLoggingPayloadSetup.get_final_response_obj(
        response_obj=response_obj, init_response_obj=None, kwargs={}
    )
    assert result == response_obj

    # Test redaction when litellm.turn_off_message_logging is True
    litellm.turn_off_message_logging = True
    try:
        model_response = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="sensitive content"))]
        )
        kwargs = {"messages": [{"role": "user", "content": "original message"}]}
        result = StandardLoggingPayloadSetup.get_final_response_obj(
            response_obj=model_response, init_response_obj=model_response, kwargs=kwargs
        )

        print("result", result)
        print("type(result)", type(result))
        # Verify response message content was redacted
        assert result["choices"][0]["message"]["content"] == "redacted-by-litellm"
        # Verify that redaction occurred in kwargs
        assert kwargs["messages"][0]["content"] == "redacted-by-litellm"
    finally:
        # Reset litellm.turn_off_message_logging to its original value
        litellm.turn_off_message_logging = False


def testget_standard_logging_payload_trace_id():
    """Test get_standard_logging_payload_trace_id with different input scenarios"""
    # Test case 1: When litellm_trace_id is provided in litellm_params
    from unittest.mock import MagicMock

    # Create a mock Logging object
    mock_logging_obj = MagicMock()
    mock_logging_obj.litellm_trace_id = "default-trace-id"

    # Test when litellm_trace_id is in litellm_params
    litellm_params = {"litellm_trace_id": "dynamic-trace-id"}
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
        logging_obj=mock_logging_obj, litellm_params=litellm_params
    )
    assert result == "dynamic-trace-id"

    # Test case 2: When litellm_trace_id is not provided in litellm_params
    litellm_params = {}
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
        logging_obj=mock_logging_obj, litellm_params=litellm_params
    )
    assert result == "default-trace-id"

    # Test case 3: When litellm_params is None
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
        logging_obj=mock_logging_obj, litellm_params={}
    )
    assert result == "default-trace-id"

    # Test case 4: When litellm_trace_id in params is not a string
    litellm_params = {"litellm_trace_id": 12345}
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
        logging_obj=mock_logging_obj, litellm_params=litellm_params
    )
    assert result == "12345"
    assert isinstance(result, str)


def testget_standard_logging_payload_trace_id_prioritizes_trace_id_when_flag_on(monkeypatch):
    """With request_correlation_in_logs on, an explicit litellm_trace_id wins over litellm_session_id."""
    from unittest.mock import MagicMock

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    mock_logging_obj = MagicMock()
    mock_logging_obj.litellm_trace_id = "default-trace-id"

    litellm_params = {"litellm_trace_id": "the-trace-id", "litellm_session_id": "the-session-id"}
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
        logging_obj=mock_logging_obj, litellm_params=litellm_params
    )
    assert result == "the-trace-id"


def testget_standard_logging_payload_trace_id_prioritizes_session_id_when_flag_off(monkeypatch):
    """With request_correlation_in_logs off (default), legacy behavior is preserved:
    litellm_session_id still wins over litellm_trace_id."""
    from unittest.mock import MagicMock

    monkeypatch.setattr(litellm, "request_correlation_in_logs", False)
    mock_logging_obj = MagicMock()
    mock_logging_obj.litellm_trace_id = "default-trace-id"

    litellm_params = {"litellm_trace_id": "the-trace-id", "litellm_session_id": "the-session-id"}
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
        logging_obj=mock_logging_obj, litellm_params=litellm_params
    )
    assert result == "the-session-id"


def testget_standard_logging_payload_session_id_when_flag_on(monkeypatch):
    """Test get_standard_logging_payload_session_id with different input scenarios, flag enabled"""
    from unittest.mock import MagicMock

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    mock_logging_obj = MagicMock()
    mock_logging_obj.litellm_session_id = ""

    # Test case 1: litellm_session_id provided directly in litellm_params
    litellm_params = {"litellm_session_id": "dynamic-session-id"}
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_session_id(
        logging_obj=mock_logging_obj, litellm_params=litellm_params
    )
    assert result == "dynamic-session-id"

    # Test case 2: falls back to metadata.session_id when not in litellm_params directly
    litellm_params = {"metadata": {"session_id": "metadata-session-id"}}
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_session_id(
        logging_obj=mock_logging_obj, litellm_params=litellm_params
    )
    assert result == "metadata-session-id"

    # Test case 3: falls back to logging_obj.litellm_session_id when nothing else is set
    mock_logging_obj.litellm_session_id = "obj-session-id"
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_session_id(
        logging_obj=mock_logging_obj, litellm_params={}
    )
    assert result == "obj-session-id"

    # Test case 4: empty string when no session id was supplied anywhere
    mock_logging_obj.litellm_session_id = ""
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_session_id(
        logging_obj=mock_logging_obj, litellm_params={}
    )
    assert result == ""

    # Test case 5: non-string session id in params is coerced to str
    litellm_params = {"litellm_session_id": 98765}
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_session_id(
        logging_obj=mock_logging_obj, litellm_params=litellm_params
    )
    assert result == "98765"
    assert isinstance(result, str)

    # Test case 6: trace_id and session_id are independent - passing only a trace id
    # must not populate session_id
    litellm_params = {"litellm_trace_id": "some-trace-id"}
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_session_id(
        logging_obj=mock_logging_obj, litellm_params=litellm_params
    )
    assert result == ""


def testget_standard_logging_payload_session_id_empty_when_flag_off(monkeypatch):
    """When request_correlation_in_logs is off (default), session_id is always empty,
    even if litellm_session_id was explicitly supplied - preserves the pre-existing
    StandardLoggingPayload shape for callers who haven't opted in."""
    from unittest.mock import MagicMock

    monkeypatch.setattr(litellm, "request_correlation_in_logs", False)
    mock_logging_obj = MagicMock()
    mock_logging_obj.litellm_session_id = "obj-session-id"

    litellm_params = {"litellm_session_id": "dynamic-session-id"}
    result = StandardLoggingPayloadSetup.get_standard_logging_payload_session_id(
        logging_obj=mock_logging_obj, litellm_params=litellm_params
    )
    assert result == ""


@pytest.fixture
def restore_verbose_logger_level() -> Iterator[None]:
    original_level: Final = verbose_logger.level
    yield
    verbose_logger.setLevel(original_level)


@pytest.mark.usefixtures(
    "_vcr_outcome_gate",
    "drain_logging_worker",
    "isolate_litellm_state",
    "setup_and_teardown",
    "restore_verbose_logger_level",
)
def test_truncate_standard_logging_payload():
    """
    1. the payload passed in is never modified, since every callback of the request shares it
    2. the `messages`, `response`, and `error_str` in the returned payload are truncated
    """
    from tests.unit.create_mock_standard_logging_payload import (
        create_standard_logging_payload_with_long_content,
    )

    _custom_logger = CustomLogger()
    standard_logging_payload: StandardLoggingPayload = create_standard_logging_payload_with_long_content()
    original_messages = standard_logging_payload["messages"]
    original_response = standard_logging_payload["response"]
    original_error_str = standard_logging_payload["error_str"]

    truncated = _custom_logger.truncate_standard_logging_payload_content(standard_logging_payload)

    assert standard_logging_payload["messages"] is original_messages
    assert standard_logging_payload["response"] is original_response
    assert standard_logging_payload["error_str"] is original_error_str

    assert truncated["messages"] != original_messages
    assert truncated["response"] != original_response
    assert truncated["error_str"] != original_error_str
    assert len(str(truncated["messages"])) < 10_500
    assert len(str(truncated["response"])) < 10_500
    assert len(str(truncated["error_str"])) < 10_500


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_truncate_standard_logging_payload_keeps_a_partial_payload_intact():
    """A payload built with only some of its fields comes back with exactly those keys and values"""
    _custom_logger = CustomLogger()
    partial_payload = StandardLoggingPayload(request_tags=["tag"], metadata=StandardLoggingMetadata())

    assert _custom_logger.truncate_standard_logging_payload_content(partial_payload) == partial_payload


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_strip_trailing_slash():
    common_api_base = "https://api.test.com"
    assert StandardLoggingPayloadSetup.strip_trailing_slash(common_api_base + "/") == common_api_base
    assert StandardLoggingPayloadSetup.strip_trailing_slash(common_api_base) == common_api_base


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_error_information():
    """Test get_error_information with different types of exceptions"""

    # Test with None
    result = StandardLoggingPayloadSetup.get_error_information(None)
    print("error_information", json.dumps(result, indent=2))
    assert result["error_code"] == ""
    assert result["error_class"] == ""
    assert result["llm_provider"] == ""

    # Test with a basic Exception
    basic_exception = Exception("Test error")
    result = StandardLoggingPayloadSetup.get_error_information(basic_exception)
    print("error_information", json.dumps(result, indent=2))
    assert result["error_code"] == ""
    assert result["error_class"] == "Exception"
    assert result["llm_provider"] == ""

    # Test with litellm exception from provider
    litellm_exception = litellm.exceptions.RateLimitError(
        message="Test error",
        llm_provider="openai",
        model="gpt-5-mini",
        response=None,
        litellm_debug_info=None,
        max_retries=None,
        num_retries=None,
    )
    result = StandardLoggingPayloadSetup.get_error_information(litellm_exception)
    print("error_information", json.dumps(result, indent=2))
    assert result["error_code"] == "429"
    assert result["error_class"] == "RateLimitError"
    assert result["llm_provider"] == "openai"
    assert result["error_message"] == "litellm.RateLimitError: Test error"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_response_time():
    """Test get_response_time with different streaming scenarios"""
    # Test case 1: Non-streaming response
    start_time = 1000.0
    end_time = 1005.0
    completion_start_time = 1003.0
    stream = False

    response_time = StandardLoggingPayloadSetup.get_response_time(
        start_time_float=start_time,
        end_time_float=end_time,
        completion_start_time_float=completion_start_time,
        stream=stream,
    )

    # For non-streaming, should return end_time - start_time
    assert response_time == 5.0

    # Test case 2: Streaming response
    start_time = 1000.0
    end_time = 1010.0
    completion_start_time = 1002.0
    stream = True

    response_time = StandardLoggingPayloadSetup.get_response_time(
        start_time_float=start_time,
        end_time_float=end_time,
        completion_start_time_float=completion_start_time,
        stream=stream,
    )

    # For streaming, should return completion_start_time - start_time
    assert response_time == 2.0


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "metadata, expected_requester_metadata",
    [
        ({"metadata": {"test": "test2"}}, {"test": "test2"}),
        ({"metadata": {"test": "test2"}, "model_id": "test-model"}, {"test": "test2"}),
        (
            {
                "metadata": {
                    "test": "test2",
                },
                "model_id": "test-model",
                "requester_metadata": {"test": "test2"},
            },
            {"test": "test2"},
        ),
    ],
)
def test_standard_logging_metadata_requester_metadata(metadata, expected_requester_metadata):
    result = StandardLoggingPayloadSetup.get_standard_logging_metadata(metadata)
    assert result["requester_metadata"] == expected_requester_metadata


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_cost_breakdown_in_standard_logging_payload():
    """
    Test that cost breakdown fields are properly included in StandardLoggingPayload.
    Tests input_cost, output_cost, tool_usage_cost, and total_cost fields.
    """
    from datetime import datetime as datetime_standard_logging

    from litellm.litellm_core_utils.litellm_logging import (
        Logging,
        get_standard_logging_object_payload,
    )

    # Create a mock logging object with cost breakdown
    logging_obj = Logging(
        model="gpt-5.5",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="completion",
        start_time=datetime_standard_logging.now(),
        litellm_call_id="test-123",
        function_id="test-function",
    )

    # Simulate cost breakdown being stored during cost calculation
    logging_obj.set_cost_breakdown(
        input_cost=0.001,
        output_cost=0.002,
        total_cost=0.0035,
        cost_for_built_in_tools_cost_usd_dollar=0.0005,
    )

    # Mock response object
    mock_response = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "model": "gpt-5.5",
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        },
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello! How can I help you today?",
                },
                "finish_reason": "stop",
            }
        ],
    }

    # Create kwargs
    kwargs = {
        "model": "gpt-5.5",
        "messages": [{"role": "user", "content": "Hello"}],
        "response_cost": 0.0035,
        "custom_llm_provider": "openai",
    }

    start_time = datetime_standard_logging.now()
    end_time = datetime_standard_logging.now()

    # Get the standard logging payload
    payload = get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj=mock_response,
        start_time=start_time,
        end_time=end_time,
        logging_obj=logging_obj,
        status="success",
    )

    # Verify the cost breakdown field is present
    assert payload is not None
    assert payload["cost_breakdown"] is not None
    assert payload["cost_breakdown"]["input_cost"] == 0.001
    assert payload["cost_breakdown"]["output_cost"] == 0.002
    assert payload["cost_breakdown"]["tool_usage_cost"] == 0.0005
    assert payload["cost_breakdown"]["total_cost"] == 0.0035
    assert payload["response_cost"] == 0.0035

    print("✅ Cost breakdown test passed!")


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_cost_breakdown_missing_in_standard_logging_payload():
    """
    Test that cost breakdown field is None when not available (e.g., for embedding calls)
    """
    from datetime import datetime as datetime_standard_logging

    from litellm.litellm_core_utils.litellm_logging import (
        Logging,
        get_standard_logging_object_payload,
    )

    # Create a mock logging object without cost breakdown
    logging_obj = Logging(
        model="gpt-5.5",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="embedding",  # Non-completion call type
        start_time=datetime_standard_logging.now(),
        litellm_call_id="test-123",
        function_id="test-function",
    )

    # No cost breakdown stored

    # Mock response object
    mock_response = {
        "object": "list",
        "data": [{"embedding": [0.1, 0.2, 0.3]}],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 10, "total_tokens": 10},
    }

    kwargs = {
        "model": "text-embedding-3-small",
        "input": ["Hello"],
        "response_cost": 0.0001,
        "custom_llm_provider": "openai",
    }

    start_time = datetime_standard_logging.now()
    end_time = datetime_standard_logging.now()

    # Get the standard logging payload
    payload = get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj=mock_response,
        start_time=start_time,
        end_time=end_time,
        logging_obj=logging_obj,
        status="success",
    )

    # Verify the cost breakdown field is None for non-completion calls
    assert payload is not None
    assert payload["cost_breakdown"] is None
    assert payload["response_cost"] == 0.0001

    print("✅ Cost breakdown missing test passed!")


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "use_combined_usage_object",
    [False, True],
    ids=["normal_usage_dict", "combined_usage_object"],
)
def test_usage_dict_roundtrip_in_payload(use_combined_usage_object):
    """
    Regression test: verify that usage data flows correctly through
    get_standard_logging_object_payload without unnecessary Pydantic round-trips.

    Checks:
    - usage_object in StandardLoggingMetadata is a plain dict with correct token values
    - prompt_tokens, completion_tokens, total_tokens on the payload match the usage dict
    - Works for both normal usage dict path and combined_usage_object (realtime API) path
    """
    from datetime import datetime as datetime_standard_logging

    from litellm.litellm_core_utils.litellm_logging import (
        Logging,
        get_standard_logging_object_payload,
    )

    logging_obj = Logging(
        model="gpt-5.5",
        messages=[{"role": "user", "content": "Hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime_standard_logging.now(),
        litellm_call_id="test-usage-roundtrip",
        function_id="test-fn",
    )

    mock_response = {
        "id": "chatcmpl-usage-test",
        "object": "chat.completion",
        "model": "gpt-5.5",
        "usage": {
            "prompt_tokens": 42,
            "completion_tokens": 58,
            "total_tokens": 100,
        },
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop",
            }
        ],
    }

    kwargs = {
        "model": "gpt-5.5",
        "messages": [{"role": "user", "content": "Hi"}],
        "response_cost": 0.01,
        "custom_llm_provider": "openai",
    }

    if use_combined_usage_object:
        kwargs["combined_usage_object"] = Usage(prompt_tokens=42, completion_tokens=58, total_tokens=100)

    start_time = datetime_standard_logging.now()
    end_time = datetime_standard_logging.now()

    payload = get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj=mock_response,
        start_time=start_time,
        end_time=end_time,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None

    # Top-level token fields must match
    assert payload["prompt_tokens"] == 42
    assert payload["completion_tokens"] == 58
    assert payload["total_tokens"] == 100

    # usage_object in metadata must be a plain dict (not a Pydantic model)
    usage_obj = payload["metadata"]["usage_object"]
    assert isinstance(usage_obj, dict)
    assert usage_obj["prompt_tokens"] == 42
    assert usage_obj["completion_tokens"] == 58
    assert usage_obj["total_tokens"] == 100


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_standard_logging_payload_uses_actual_model_for_azure_router():
    from litellm.litellm_core_utils.litellm_logging import (
        Logging,
        get_standard_logging_object_payload,
    )

    logging_obj = Logging(
        model="azure_ai/model-router",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="completion",
        start_time=datetime_standard_logging.now(),
        litellm_call_id="test-azure-router-opt-in",
        function_id="test-fn",
    )

    kwargs = {
        "model": "azure_ai/model-router",
        "messages": [{"role": "user", "content": "Hello"}],
        "response_cost": 0.00001,
        "custom_llm_provider": "azure_ai",
    }
    mock_response = {
        "id": "chatcmpl-azure-router-opt-in",
        "object": "chat.completion",
        "model": "azure_ai/gpt-5-nano-2025-08-07",
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
    }

    payload = get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj=mock_response,
        start_time=datetime_standard_logging.now(),
        end_time=datetime_standard_logging.now(),
        logging_obj=logging_obj,
        status="success",
    )
    assert payload is not None
    assert payload["model"] == "azure_ai/gpt-5-nano-2025-08-07"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_standard_logging_payload_uses_actual_model_for_azure_router_with_underscore():
    from litellm.litellm_core_utils.litellm_logging import (
        Logging,
        get_standard_logging_object_payload,
    )

    logging_obj = Logging(
        model="azure_ai/model_router",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="completion",
        start_time=datetime_standard_logging.now(),
        litellm_call_id="test-azure-router-underscore",
        function_id="test-fn",
    )

    kwargs = {
        "model": "azure_ai/model_router",
        "messages": [{"role": "user", "content": "Hello"}],
        "response_cost": 0.00001,
        "custom_llm_provider": "azure_ai",
    }
    mock_response = {
        "id": "chatcmpl-azure-router-underscore",
        "object": "chat.completion",
        "model": "azure_ai/gpt-5-nano-2025-08-07",
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
    }

    payload = get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj=mock_response,
        start_time=datetime_standard_logging.now(),
        end_time=datetime_standard_logging.now(),
        logging_obj=logging_obj,
        status="success",
    )
    assert payload is not None
    assert payload["model"] == "azure_ai/gpt-5-nano-2025-08-07"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_merge_litellm_metadata_basic():
    """
    Test that merge_litellm_metadata correctly merges metadata and litellm_metadata.
    User API key fields (from metadata) should take precedence over model-related fields (from litellm_metadata).
    """
    litellm_params = {
        "metadata": {
            "user_api_key": "test-key-123",
            "user_api_key_user_id": "user-456",
            "user_api_key_team_id": "team-789",
        },
        "litellm_metadata": {
            "model_group": "gpt-4-group",
            "model_info": {"id": "model-123"},
            "tags": ["tag1", "tag2"],
        },
    }

    result = StandardLoggingPayloadSetup.merge_litellm_metadata(litellm_params)

    # Check that user API key fields are present
    assert result["user_api_key"] == "test-key-123"
    assert result["user_api_key_user_id"] == "user-456"
    assert result["user_api_key_team_id"] == "team-789"

    # Check that model-related fields are present
    assert result["model_group"] == "gpt-4-group"
    assert result["model_info"] == {"id": "model-123"}
    assert result["tags"] == ["tag1", "tag2"]


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_merge_litellm_metadata_precedence():
    """
    Test that metadata fields take precedence over litellm_metadata when there are conflicts.
    """
    litellm_params = {
        "metadata": {
            "tags": ["user-tag1", "user-tag2"],
            "custom_field": "from_metadata",
        },
        "litellm_metadata": {
            "tags": ["model-tag1", "model-tag2"],  # This should NOT overwrite
            "custom_field": "from_litellm_metadata",  # This should NOT overwrite
            "model_group": "gpt-4-group",  # This should be included
        },
    }

    result = StandardLoggingPayloadSetup.merge_litellm_metadata(litellm_params)

    # metadata values should take precedence
    assert result["tags"] == ["user-tag1", "user-tag2"]
    assert result["custom_field"] == "from_metadata"

    # litellm_metadata values should only be included if not in metadata
    assert result["model_group"] == "gpt-4-group"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_merge_litellm_metadata_skip_non_serializable():
    """
    Test that non-serializable objects like UserAPIKeyAuth are skipped.
    """
    user_api_key_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id="test-team",
    )

    litellm_params = {
        "metadata": {
            "user_api_key": "test-key-123",
            "user_api_key_auth": user_api_key_auth,  # This should be skipped
            "safe_field": "safe_value",
        },
        "litellm_metadata": {
            "model_group": "gpt-4-group",
        },
    }

    result = StandardLoggingPayloadSetup.merge_litellm_metadata(litellm_params)

    # user_api_key_auth should be skipped
    assert "user_api_key_auth" not in result

    # Other fields should be present
    assert result["user_api_key"] == "test-key-123"
    assert result["safe_field"] == "safe_value"
    assert result["model_group"] == "gpt-4-group"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_merge_litellm_metadata_empty_params():
    """
    Test that merge_litellm_metadata handles empty or missing metadata gracefully.
    """
    # Test with empty litellm_params
    result = StandardLoggingPayloadSetup.merge_litellm_metadata({})
    assert result == {}

    # Test with only metadata
    litellm_params = {
        "metadata": {
            "user_api_key": "test-key",
        }
    }
    result = StandardLoggingPayloadSetup.merge_litellm_metadata(litellm_params)
    assert result == {"user_api_key": "test-key"}

    # Test with only litellm_metadata
    litellm_params = {
        "litellm_metadata": {
            "model_group": "gpt-4-group",
        }
    }
    result = StandardLoggingPayloadSetup.merge_litellm_metadata(litellm_params)
    assert result == {"model_group": "gpt-4-group"}

    # Test with None values
    litellm_params = {
        "metadata": None,
        "litellm_metadata": None,
    }
    result = StandardLoggingPayloadSetup.merge_litellm_metadata(litellm_params)
    assert result == {}


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_merge_litellm_metadata_bedrock_passthrough_scenario():
    """
    Test merge_litellm_metadata in a Bedrock passthrough scenario where both
    user API key metadata and model metadata need to be merged.

    This is the specific scenario that was fixed - bedrock passthrough requests
    should include complete user authentication metadata in logging.
    """
    litellm_params = {
        "metadata": {
            # User API key fields from authentication
            "user_api_key": "sk-bedrock-test-key-123",
            "user_api_key_hash": "hashed-key-123",
            "user_api_key_user_id": "bedrock-user-456",
            "user_api_key_team_id": "bedrock-team-789",
            "user_api_key_org_id": "bedrock-org-101",
            "user_api_key_alias": "bedrock-key-alias",
            "user_api_key_team_alias": "bedrock-team-alias",
            "user_api_key_end_user_id": "end-user-123",
            "user_api_key_request_route": "/bedrock/model/invoke",
        },
        "litellm_metadata": {
            # Model-related fields from Bedrock configuration
            "model_group": "bedrock-claude-group",
            "model_info": {
                "id": "anthropic.claude-3-sonnet",
                "mode": "chat",
            },
            "aws_region_name": "us-east-1",
            "tags": ["production", "bedrock"],
        },
    }

    result = StandardLoggingPayloadSetup.merge_litellm_metadata(litellm_params)

    # Verify all user API key fields are present
    assert result["user_api_key"] == "sk-bedrock-test-key-123"
    assert result["user_api_key_hash"] == "hashed-key-123"
    assert result["user_api_key_user_id"] == "bedrock-user-456"
    assert result["user_api_key_team_id"] == "bedrock-team-789"
    assert result["user_api_key_org_id"] == "bedrock-org-101"
    assert result["user_api_key_alias"] == "bedrock-key-alias"
    assert result["user_api_key_team_alias"] == "bedrock-team-alias"
    assert result["user_api_key_end_user_id"] == "end-user-123"
    assert result["user_api_key_request_route"] == "/bedrock/model/invoke"

    # Verify all model-related fields are present
    assert result["model_group"] == "bedrock-claude-group"
    assert result["model_info"] == {
        "id": "anthropic.claude-3-sonnet",
        "mode": "chat",
    }
    assert result["aws_region_name"] == "us-east-1"
    assert result["tags"] == ["production", "bedrock"]

    # Verify total number of fields (9 user fields + 4 model fields = 13)
    assert len(result) == 13


service_logger = ServiceLogging()


def setup_logging():
    return Logging(
        model="gpt-5.5",
        messages=[{"role": "user", "content": "Hello, world!"}],
        stream=False,
        call_type="completion",
        start_time=datetime_unit_test.now(),
        litellm_call_id="123",
        function_id="456",
    )


@pytest.fixture
def datetime_class_as_module_global(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "datetime", datetime_standard_logging)


@pytest.mark.usefixtures("datetime_class_as_module_global")
@pytest.mark.parametrize("disable_no_log_param", [True, False])
def test_litellm_logging_no_log_param(monkeypatch, disable_no_log_param):
    monkeypatch.setattr(litellm, "global_disable_no_log_param", disable_no_log_param)
    from litellm.litellm_core_utils.litellm_logging import Logging

    litellm.success_callback = ["langfuse"]
    litellm_call_id = "my-unique-call-id"
    litellm_logging_obj = Logging(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        litellm_call_id=litellm_call_id,
        start_time=datetime.now(),
        function_id="1234",
    )

    should_run = litellm_logging_obj.should_run_callback(
        callback="langfuse",
        litellm_params={"no-log": True},
        event_hook="success_handler",
    )

    if disable_no_log_param:
        assert should_run is True
    else:
        assert should_run is False

    proxy_callback = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(DualCache()))
    should_run_proxy_callback = litellm_logging_obj.should_run_callback(
        callback=proxy_callback,
        litellm_params={"no-log": True},
        event_hook="success_handler",
    )
    assert should_run_proxy_callback is True

    from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles

    managed_files_callback = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=MagicMock())
    should_run_managed_files_callback = litellm_logging_obj.should_run_callback(
        callback=managed_files_callback,
        litellm_params={"no-log": True},
        event_hook="success_handler",
    )
    assert should_run_managed_files_callback is True

    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger

    should_run_spend_callback = litellm_logging_obj.should_run_callback(
        callback=ProxyDBLogger(),
        litellm_params={"no-log": True},
        event_hook="success_handler",
    )
    assert should_run_spend_callback is True


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_get_callback_name():
    """
    Ensure we can get the name of a callback
    """
    logging = setup_logging()

    # Test function with __name__
    def test_func():
        pass

    assert logging._get_callback_name(test_func) == "test_func"

    # Test function with __func__
    class TestClass:
        def method(self):
            pass

    bound_method = TestClass().method
    assert logging._get_callback_name(bound_method) == "method"

    # Test string callback
    assert logging._get_callback_name("callback_string") == "callback_string"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_is_internal_litellm_proxy_callback():
    """
    Ensure we can determine if a callback is an internal litellm proxy callback

    eg. `_PROXY_MaxIterationsHandler`, `_PROXY_CacheControlCheck`
    """
    logging = setup_logging()

    assert logging._is_internal_litellm_proxy_callback(PROXY_MaxIterationsHandler) == True

    # Test non-internal callbacks
    def regular_callback():
        pass

    assert logging._is_internal_litellm_proxy_callback(regular_callback) == False

    # Test string callback
    assert logging._is_internal_litellm_proxy_callback("callback_string") == False


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_should_run_sync_callbacks_for_async_calls():
    """
    Ensure we can determine if we should run sync callbacks for async calls

    Note: We don't want to run sync callbacks for async calls because we don't want to block the event loop
    """
    logging = setup_logging()

    # Test with no callbacks
    logging.dynamic_success_callbacks = None
    litellm.success_callback = []
    assert logging._should_run_sync_callbacks_for_async_calls() == False

    # Test with regular callback
    def regular_callback():
        pass

    litellm.success_callback = [regular_callback]
    assert logging._should_run_sync_callbacks_for_async_calls() == True

    # Test with internal callback only
    litellm.success_callback = [PROXY_MaxIterationsHandler]
    assert logging._should_run_sync_callbacks_for_async_calls() == False


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_remove_internal_litellm_callbacks():
    logging = setup_logging()

    def regular_callback():
        pass

    callbacks = [
        regular_callback,
        PROXY_MaxIterationsHandler,
        PROXY_CacheControlCheck,
        "string_callback",
    ]

    filtered = logging._remove_internal_litellm_callbacks(callbacks)
    assert len(filtered) == 2  # Should only keep regular_callback and string_callback
    assert regular_callback in filtered
    assert "string_callback" in filtered
    assert PROXY_MaxIterationsHandler not in filtered
    assert PROXY_CacheControlCheck not in filtered


@pytest.mark.asyncio
async def test_background_interaction_completion_logs_while_in_progress_handler_is_parked(monkeypatch):
    """
    The create's in_progress success handler can still be parked on awaited work when
    the settlement arrives. The completed result is the only event carrying usage and
    cost, so it has to reach the success callbacks whatever the one-success-log-per-request
    dedupe does, or the settlement is marked billed with no spend row behind it.
    """
    from litellm.litellm_core_utils import litellm_logging
    from litellm.types.interactions import InteractionsAPIResponse

    class CountingLogger(CustomLogger):
        def __init__(self):
            super().__init__()
            self.logged_results: list[object] = []

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            self.logged_results.append(response_obj)

    counting_logger: Final = CountingLogger()
    monkeypatch.setattr(litellm, "_async_success_callback", [counting_logger])

    in_progress_parked: Final = asyncio.Event()
    release_in_progress: Final = asyncio.Event()
    real_truncate: Final = litellm_logging.truncate_base64_in_messages_async
    calls: list[int] = []

    async def parked_then_real_truncate(messages):
        calls.append(1)
        if len(calls) == 1:
            in_progress_parked.set()
            await release_in_progress.wait()
        return await real_truncate(messages)

    monkeypatch.setattr(litellm_logging, "truncate_base64_in_messages_async", parked_then_real_truncate)

    logging_obj: Final = _interactions_logging_obj(stream=False)
    in_progress: Final = InteractionsAPIResponse(id="interactions/abc", model="gemini-2.5-flash", status="in_progress")
    completed: Final = InteractionsAPIResponse(
        id="interactions/abc",
        model="gemini-2.5-flash",
        status="completed",
        steps=[],
        usage=dict(INTERACTIONS_USAGE_BLOCK),
    )

    first: Final = asyncio.create_task(logging_obj.async_success_handler(result=in_progress))
    await in_progress_parked.wait()
    completion: Final = asyncio.create_task(logging_obj.async_log_background_interaction_completion(result=completed))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    release_in_progress.set()
    await first
    await completion

    assert counting_logger.logged_results == [completed, in_progress], counting_logger.logged_results


class CompletionCustomHandler(
    CustomLogger
):  # https://docs.litellm.ai/docs/observability/custom_callback#callback-class
    """
    The set of expected inputs to a custom handler for a
    """

    # Class variables or attributes
    def __init__(self):
        self.errors = []
        self.states: List[
            Literal[
                "sync_pre_api_call",
                "async_pre_api_call",
                "post_api_call",
                "sync_stream",
                "async_stream",
                "sync_success",
                "async_success",
                "sync_failure",
                "async_failure",
            ]
        ] = []

    def log_pre_api_call(self, model, messages, kwargs):
        try:
            self.states.append("sync_pre_api_call")
            ## MODEL
            assert isinstance(model, str)
            ## MESSAGES
            assert isinstance(messages, list)
            ## KWARGS
            assert isinstance(kwargs["model"], str)
            assert isinstance(kwargs["messages"], list)
            assert isinstance(kwargs["optional_params"], dict)
            assert isinstance(kwargs["litellm_params"], dict)
            assert isinstance(kwargs["start_time"], (datetime, type(None)))
            assert isinstance(kwargs["stream"], bool)
            assert isinstance(kwargs["user"], (str, type(None)))
            ### METADATA
            metadata_value = kwargs["litellm_params"].get("metadata")
            assert metadata_value is None or isinstance(metadata_value, dict)
            if metadata_value is not None:
                if litellm.turn_off_message_logging is True:
                    assert metadata_value["raw_request"] is LiteLLMCommonStrings.redacted_by_litellm.value
                else:
                    assert "raw_request" not in metadata_value or isinstance(metadata_value["raw_request"], str)
        except Exception:
            print(f"Assertion Error: {traceback.format_exc()}")
            self.errors.append(traceback.format_exc())

    def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        try:
            self.states.append("post_api_call")
            ## START TIME
            assert isinstance(start_time, datetime)
            ## END TIME
            assert end_time == None
            ## RESPONSE OBJECT
            assert response_obj == None
            ## KWARGS
            assert isinstance(kwargs["model"], str)
            assert isinstance(kwargs["messages"], list)
            assert isinstance(kwargs["optional_params"], dict)
            assert isinstance(kwargs["litellm_params"], dict)
            assert isinstance(kwargs["start_time"], (datetime, type(None)))
            assert isinstance(kwargs["stream"], bool)
            assert isinstance(kwargs["user"], (str, type(None)))
            assert isinstance(kwargs["input"], (list, dict, str))
            assert isinstance(kwargs["api_key"], (str, type(None)))
            assert (
                isinstance(
                    kwargs["original_response"],
                    (str, litellm.CustomStreamWrapper, BaseModel),
                )
                or inspect.iscoroutine(kwargs["original_response"])
                or inspect.isasyncgen(kwargs["original_response"])
            )
            assert isinstance(kwargs["additional_args"], (dict, type(None)))
            assert isinstance(kwargs["log_event_type"], str)
        except Exception:
            print(f"Assertion Error: {traceback.format_exc()}")
            self.errors.append(traceback.format_exc())

    async def async_log_stream_event(self, kwargs, response_obj, start_time, end_time):
        try:
            self.states.append("async_stream")
            ## START TIME
            assert isinstance(start_time, datetime)
            ## END TIME
            assert isinstance(end_time, datetime)
            ## RESPONSE OBJECT
            assert isinstance(response_obj, litellm.ModelResponseStream)
            ## KWARGS
            assert isinstance(kwargs["model"], str)
            assert isinstance(kwargs["messages"], list) and isinstance(kwargs["messages"][0], dict)
            assert isinstance(kwargs["optional_params"], dict)
            assert isinstance(kwargs["litellm_params"], dict)
            assert isinstance(kwargs["start_time"], (datetime, type(None)))
            assert isinstance(kwargs["stream"], bool)
            assert isinstance(kwargs["user"], (str, type(None)))
            assert (isinstance(kwargs["input"], list) and isinstance(kwargs["input"][0], dict)) or isinstance(
                kwargs["input"], (dict, str)
            )
            assert isinstance(kwargs["api_key"], (str, type(None)))
            assert (
                isinstance(kwargs["original_response"], (str, litellm.CustomStreamWrapper))
                or inspect.isasyncgen(kwargs["original_response"])
                or inspect.iscoroutine(kwargs["original_response"])
            )
            assert isinstance(kwargs["additional_args"], (dict, type(None)))
            assert isinstance(kwargs["log_event_type"], str)
        except Exception:
            print(f"Assertion Error: {traceback.format_exc()}")
            self.errors.append(traceback.format_exc())

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            print(f"\n\nkwargs={kwargs}\n\n")
            print(
                json.dumps(kwargs, default=str)
            )  # this is a test to confirm no circular references are in the logging object

            self.states.append("sync_success")
            ## START TIME
            assert isinstance(start_time, datetime)
            ## END TIME
            assert isinstance(end_time, datetime)
            ## RESPONSE OBJECT
            assert isinstance(
                response_obj,
                (
                    litellm.ModelResponse,
                    litellm.EmbeddingResponse,
                    litellm.ImageResponse,
                ),
            )
            ## KWARGS
            assert isinstance(kwargs["model"], str)
            assert isinstance(kwargs["messages"], list) and isinstance(kwargs["messages"][0], dict)
            assert isinstance(kwargs["optional_params"], dict)
            assert isinstance(kwargs["litellm_params"], dict)
            assert isinstance(kwargs["litellm_params"]["api_base"], str)
            assert kwargs["cache_hit"] is None or isinstance(kwargs["cache_hit"], bool)
            assert isinstance(kwargs["start_time"], (datetime, type(None)))
            assert isinstance(kwargs["stream"], bool)
            assert isinstance(kwargs["user"], (str, type(None)))
            assert (
                isinstance(kwargs["input"], list)
                and (isinstance(kwargs["input"][0], dict) or isinstance(kwargs["input"][0], str))
            ) or isinstance(kwargs["input"], (dict, str))
            assert isinstance(kwargs["api_key"], (str, type(None)))
            assert isinstance(
                kwargs["original_response"],
                (str, litellm.CustomStreamWrapper, BaseModel),
            ), "Original Response={}. Allowed types=[str, litellm.CustomStreamWrapper, BaseModel]".format(
                kwargs["original_response"]
            )
            assert isinstance(kwargs["additional_args"], (dict, type(None)))
            assert isinstance(kwargs["log_event_type"], str)
            assert isinstance(kwargs["response_cost"], (float, type(None)))
        except Exception:
            print(f"Assertion Error: {traceback.format_exc()}")
            self.errors.append(traceback.format_exc())

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        try:
            print(f"kwargs: {kwargs}")
            self.states.append("sync_failure")
            ## START TIME
            assert isinstance(start_time, datetime)
            ## END TIME
            assert isinstance(end_time, datetime)
            ## RESPONSE OBJECT
            assert response_obj == None
            ## KWARGS
            assert isinstance(kwargs["model"], str)
            assert isinstance(kwargs["messages"], list) and isinstance(kwargs["messages"][0], dict)

            assert isinstance(kwargs["optional_params"], dict)
            assert isinstance(kwargs["litellm_params"], dict)
            assert isinstance(kwargs["litellm_params"]["metadata"], Optional[dict])
            assert isinstance(kwargs["start_time"], (datetime, type(None)))
            assert isinstance(kwargs["stream"], bool)
            assert isinstance(kwargs["user"], (str, type(None)))
            assert (isinstance(kwargs["input"], list) and isinstance(kwargs["input"][0], dict)) or isinstance(
                kwargs["input"], (dict, str)
            )
            assert isinstance(kwargs["api_key"], (str, type(None)))
            assert (
                isinstance(kwargs["original_response"], (str, litellm.CustomStreamWrapper))
                or kwargs["original_response"] == None
            )
            assert isinstance(kwargs["additional_args"], (dict, type(None)))
            assert isinstance(kwargs["log_event_type"], str)
        except Exception:
            print(f"Assertion Error: {traceback.format_exc()}")
            self.errors.append(traceback.format_exc())

    async def async_log_pre_api_call(self, model, messages, kwargs):
        try:
            self.states.append("async_pre_api_call")
            ## MODEL
            assert isinstance(model, str)
            ## MESSAGES
            assert isinstance(messages, list) and isinstance(messages[0], dict)
            ## KWARGS
            assert isinstance(kwargs["model"], str)
            assert isinstance(kwargs["messages"], list) and isinstance(kwargs["messages"][0], dict)
            assert isinstance(kwargs["optional_params"], dict)
            assert isinstance(kwargs["litellm_params"], dict)
            assert isinstance(kwargs["start_time"], (datetime, type(None)))
            assert isinstance(kwargs["stream"], bool)
            assert isinstance(kwargs["user"], (str, type(None)))
        except Exception as e:
            print(f"Assertion Error: {traceback.format_exc()}")
            self.errors.append(traceback.format_exc())

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            print("in async_log_success_event", kwargs, response_obj, start_time, end_time)
            self.states.append("async_success")
            ## START TIME
            assert isinstance(start_time, datetime)
            ## END TIME
            assert isinstance(end_time, datetime)
            ## RESPONSE OBJECT
            assert isinstance(
                response_obj,
                (
                    litellm.ModelResponse,
                    litellm.EmbeddingResponse,
                    litellm.TextCompletionResponse,
                ),
            )
            ## KWARGS
            assert isinstance(kwargs["model"], str)
            assert isinstance(kwargs["messages"], list)
            assert isinstance(kwargs["optional_params"], dict)
            assert isinstance(kwargs["litellm_params"], dict)
            assert isinstance(kwargs["litellm_params"]["api_base"], str)
            assert isinstance(kwargs["start_time"], (datetime, type(None)))
            assert isinstance(kwargs["stream"], bool)
            assert isinstance(kwargs["completion_start_time"], datetime)
            assert kwargs["cache_hit"] is None or isinstance(kwargs["cache_hit"], bool)
            assert isinstance(kwargs["user"], (str, type(None)))
            assert isinstance(kwargs["input"], (list, dict, str))
            assert isinstance(kwargs["api_key"], (str, type(None)))
            assert (
                isinstance(kwargs["original_response"], (str, litellm.CustomStreamWrapper))
                or inspect.isasyncgen(kwargs["original_response"])
                or inspect.iscoroutine(kwargs["original_response"])
            )
            assert isinstance(kwargs["additional_args"], (dict, type(None)))
            assert isinstance(kwargs["log_event_type"], str)
            assert kwargs["cache_hit"] is None or isinstance(kwargs["cache_hit"], bool)
            assert isinstance(kwargs["response_cost"], (float, type(None)))
        except Exception:
            print(f"Assertion Error: {traceback.format_exc()}")
            self.errors.append(traceback.format_exc())

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        try:
            self.states.append("async_failure")
            ## START TIME
            assert isinstance(start_time, datetime)
            ## END TIME
            assert isinstance(end_time, datetime)
            ## RESPONSE OBJECT
            assert response_obj == None
            ## KWARGS
            assert isinstance(kwargs["model"], str)
            assert isinstance(kwargs["messages"], list)
            assert isinstance(kwargs["optional_params"], dict)
            assert isinstance(kwargs["litellm_params"], dict)
            assert isinstance(kwargs["start_time"], (datetime, type(None)))
            assert isinstance(kwargs["stream"], bool)
            assert isinstance(kwargs["user"], (str, type(None)))
            assert isinstance(kwargs["input"], (list, str, dict))
            assert isinstance(kwargs["api_key"], (str, type(None)))
            assert (
                isinstance(kwargs["original_response"], (str, litellm.CustomStreamWrapper))
                or inspect.isasyncgen(kwargs["original_response"])
                or inspect.iscoroutine(kwargs["original_response"])
                or kwargs["original_response"] == None
            )
            assert isinstance(kwargs["additional_args"], (dict, type(None)))
            assert isinstance(kwargs["log_event_type"], str)
        except Exception:
            print(f"Assertion Error: {traceback.format_exc()}")
            self.errors.append(traceback.format_exc())


def test_masking_function_isolated_from_other_loggers():
    from litellm.litellm_core_utils.litellm_logging import (
        scrub_sensitive_keys_in_metadata,
    )

    def my_masking_fn(data):
        return data

    litellm_params = {
        "metadata": {
            "langfuse_masking_function": my_masking_fn,
            "other_key": "other_value",
        }
    }

    result = scrub_sensitive_keys_in_metadata(litellm_params)

    assert "langfuse_masking_function" not in result["metadata"]

    assert result.get("_langfuse_masking_function") == my_masking_fn

    assert result["metadata"]["other_key"] == "other_value"


def test_masking_function_not_in_metadata_when_not_provided():
    from litellm.litellm_core_utils.litellm_logging import (
        scrub_sensitive_keys_in_metadata,
    )

    litellm_params = {
        "metadata": {
            "some_key": "some_value",
        }
    }

    result = scrub_sensitive_keys_in_metadata(litellm_params)

    assert "_langfuse_masking_function" not in result

    assert result["metadata"]["some_key"] == "some_value"


def test_copy_for_new_call_logs_a_turn_under_its_own_call_id_against_the_connections_reservation() -> None:
    reservation: Final[dict[str, object]] = {"reserved_cost": 0.5, "entries": []}
    connection: Final = LitellmLogging(
        model="gpt-5.4",
        messages=[],
        stream=False,
        call_type=CallTypes.aresponses_websocket.value,
        start_time=time.time(),
        litellm_call_id="connection-call",
        function_id="connection-call",
    )
    connection.litellm_params = {
        "litellm_call_id": "connection-call",
        "metadata": {"user_api_key": "hashed-key", "user_api_key_budget_reservation": reservation},
    }
    connection.model_call_details["litellm_params"] = connection.litellm_params
    turn_start: Final = datetime.datetime(2026, 1, 1, 12, 0, 0)

    turn: Final = connection.copy_for_new_call(litellm_call_id="turn-1", start_time=turn_start)

    assert (turn.litellm_call_id, turn.start_time) == ("turn-1", turn_start)
    assert (turn.model_call_details["litellm_call_id"], turn.model_call_details["start_time"]) == ("turn-1", turn_start)
    assert turn.model_call_details["litellm_params"]["litellm_call_id"] == "turn-1"
    assert turn.litellm_params["metadata"]["user_api_key"] == "hashed-key"
    assert turn.litellm_params["metadata"]["user_api_key_budget_reservation"] is reservation
    turn.litellm_params["metadata"]["turn_only"] = True
    assert "turn_only" not in connection.litellm_params["metadata"]
    assert (connection.litellm_call_id, connection.model_call_details["litellm_call_id"]) == (
        "connection-call",
        "connection-call",
    )


@pytest.mark.parametrize("response_id, expected_row_id", [(None, "turn-7"), ("resp_9", "resp_9")])
def test_a_websocket_turn_row_is_keyed_by_the_response_id_or_else_its_call_id(
    logging_obj: LitellmLogging, response_id: str | None, expected_row_id: str
) -> None:
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    now: Final = datetime_unit_test(2026, 1, 1, 12, 0, 0)
    payload: Final = get_standard_logging_object_payload(
        kwargs={"litellm_call_id": "turn-7", "litellm_params": {"metadata": {}}},
        init_response_obj=LiteLLMRealtimeStreamLoggingObject(id=response_id, usage=Usage(), results=[]),
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )
    assert payload is not None
    assert payload["id"] == expected_row_id


@pytest.mark.parametrize("for_async_request, expected_s3_writes", [(True, 1), (False, 0)])
def test_legacy_s3_logs_a_streamed_anthropic_messages_call_handed_off_from_the_async_side(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, for_async_request: bool, expected_s3_writes: int
) -> None:
    """LIT-9834: the /v1/messages stream handler stores ``complete_streaming_response`` before any logger runs.

    The one hand-off from the async side (``for_async_request=True``) must still reach the legacy ``s3`` writer,
    while the chunk-by-chunk sync path (``for_async_request=False``) keeps treating a stored response as logged."""
    complete_response: Final = ModelResponse(
        id="msg_fake_stream_001",
        model="claude-sonnet-4-5",
        choices=[
            {
                "message": {"role": "assistant", "content": "Hello from the fake upstream"},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        usage={"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14},
    )
    logging_obj.stream = True
    logging_obj.call_type = "anthropic_messages"
    logging_obj.model_call_details["litellm_params"] = {"aanthropic_messages": True}
    logging_obj.litellm_params = logging_obj.model_call_details["litellm_params"]
    logging_obj.model_call_details["complete_streaming_response"] = complete_response
    s3_writer: Final = MagicMock()
    monkeypatch.setattr(litellm_logging, "s3Logger", s3_writer)
    monkeypatch.setattr(litellm, "success_callback", ["s3"])
    now: Final = datetime_unit_test(2026, 1, 1, 12, 0, 0)

    logging_obj.success_handler(complete_response, start_time=now, end_time=now, for_async_request=for_async_request)

    assert s3_writer.log_event.call_count == expected_s3_writes
    if expected_s3_writes:
        assert s3_writer.log_event.call_args.kwargs["response_obj"] is complete_response


_GO_PRICED_MESSAGE: Final = {
    "id": "msg_go",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "answer"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1200, "output_tokens": 300, "cost": 0, "opencode": {"list_cost": 0.00412}},
}


@pytest.mark.parametrize(
    ("usage", "expected_header"),
    (
        ({"input_tokens": 1200, "output_tokens": 300, "cost": 0, "opencode": {"list_cost": 0.00412}}, 0.00412),
        ({"input_tokens": 1200, "output_tokens": 300}, None),
    ),
    ids=("list-cost-reported", "no-list-cost-keeps-the-price-map"),
)
def test_native_messages_body_carries_the_reported_list_cost_into_the_priced_response(usage, expected_header):
    logging_obj = _anthropic_messages_logging_obj()
    logging_obj.stream = False
    logging_obj.optional_params = {}
    logging_obj.model_call_details["custom_llm_provider"] = "opencode_go"

    priced = logging_obj.billable_result({**_GO_PRICED_MESSAGE, "usage": usage})

    assert isinstance(priced, ModelResponse)
    headers = priced._hidden_params.get("additional_headers") or {}
    assert headers.get("llm_provider-x-litellm-response-cost") == expected_header


_NATIVE_PRICED_MESSAGE: Final = {
    "id": "msg_native",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-4-5",
    "content": [{"type": "text", "text": "answer"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1200, "output_tokens": 300},
}


def _native_anthropic_messages_logging_obj() -> LitellmLogging:
    logging_obj: Final = _anthropic_messages_logging_obj()
    logging_obj.stream = False
    logging_obj.optional_params = {}
    logging_obj.model = "claude-haiku-4-5"
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    return logging_obj


@pytest.mark.parametrize(
    "served_body",
    (
        {**_NATIVE_PRICED_MESSAGE, "content": None},
        {key: value for key, value in _NATIVE_PRICED_MESSAGE.items() if key != "content"},
    ),
    ids=("content-null", "content-missing"),
)
def test_a_native_messages_body_without_content_is_priced_from_its_usage(served_body: dict[str, object]) -> None:
    """Regression: #48254 converted every native /v1/messages body before pricing it, and the conversion
    raised on a 200 whose ``content`` was null or missing, turning the served 200 into a 500."""
    with_content: Final = _native_anthropic_messages_logging_obj().response_cost_calculator(
        result=_NATIVE_PRICED_MESSAGE
    )
    assert with_content is not None and with_content > 0

    without_content: Final = _native_anthropic_messages_logging_obj().response_cost_calculator(result=served_body)

    assert without_content == with_content


def _fast_mode_native_logging_obj(requested_speed: str | None) -> LitellmLogging:
    logging_obj: Final = _native_anthropic_messages_logging_obj()
    logging_obj.model = "claude-opus-5"
    logging_obj.model_call_details["model"] = "claude-opus-5"
    logging_obj.optional_params = {"speed": requested_speed} if requested_speed else {}
    return logging_obj


def test_a_native_messages_body_without_a_reported_speed_bills_the_requested_speed() -> None:
    """A fast-mode request whose upstream usage block omits ``speed`` is still billed at the fast rate,
    the same rate the spend row applies from the request's ``speed``."""
    body: Final = {**_NATIVE_PRICED_MESSAGE, "model": "claude-opus-5"}
    standard: Final = _fast_mode_native_logging_obj(None).response_cost_calculator(result=body)
    reported_fast: Final = _fast_mode_native_logging_obj(None).response_cost_calculator(
        result={**body, "usage": {**_NATIVE_PRICED_MESSAGE["usage"], "speed": "fast"}}
    )
    assert standard is not None and reported_fast is not None and reported_fast > standard

    requested_fast: Final = _fast_mode_native_logging_obj("fast").response_cost_calculator(result=body)

    assert requested_fast == reported_fast


def test_record_native_bedrock_guardrail_bills_when_the_metadata_is_none() -> None:
    import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj = Logging(
        model="bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime.now(),
        litellm_call_id="call-none-metadata",
        function_id="fn",
    )
    logging_obj.model_call_details["litellm_params"] = {"metadata": None}
    trace = {"guardrail": {"inputAssessment": {"gid": {"invocationMetrics": {"usage": {"contentPolicyUnits": 2}}}}}}

    logging_obj.record_native_bedrock_guardrail({"trace": trace})

    (entry,) = logging_obj.model_call_details["litellm_params"]["metadata"]["standard_logging_guardrail_information"]
    assert entry["guardrail_usage"] == {"contentPolicyUnits": 2}
    assert entry["guardrail_cost"] > 0


def test_record_native_bedrock_guardrail_bills_nothing_for_a_response_served_from_cache() -> None:
    import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj = Logging(
        model="bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime.now(),
        litellm_call_id="call-cache-hit",
        function_id="fn",
    )
    logging_obj.model_call_details["litellm_params"] = {"metadata": {}}
    trace = {"guardrail": {"inputAssessment": {"gid": {"invocationMetrics": {"usage": {"contentPolicyUnits": 2}}}}}}
    cached = litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "hi"}}], model="x")
    setattr(cached, "trace", trace)
    cached._hidden_params = {"cache_hit": True}

    logging_obj.record_native_bedrock_guardrail(cached)
    logging_obj.model_call_details["cache_hit"] = True
    logging_obj.record_native_bedrock_guardrail({"trace": trace})

    assert "standard_logging_guardrail_information" not in logging_obj.model_call_details["litellm_params"]["metadata"]


def test_record_native_bedrock_guardrail_bills_each_call_its_own_trace_when_calls_share_one_metadata_dict() -> None:
    import datetime

    from litellm.cost.shared.guardrail_cost import guardrail_information_cost
    from litellm.litellm_core_utils.litellm_logging import Logging

    shared_metadata = {"tag": "x"}
    traces = tuple(
        {"guardrail": {"inputAssessment": {"gid": {"invocationMetrics": {"usage": {"contentPolicyUnits": units}}}}}}
        for units in (1, 2)
    )
    costs = []
    for call_index, trace in enumerate(traces):
        logging_obj = Logging(
            model="bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0",
            messages=[{"role": "user", "content": "hello"}],
            stream=False,
            call_type="completion",
            start_time=datetime.datetime.now(),
            litellm_call_id=f"call-shared-metadata-{call_index}",
            function_id="fn",
        )
        logging_obj.model_call_details["litellm_params"] = {"metadata": shared_metadata}
        logging_obj.record_native_bedrock_guardrail({"trace": trace})
        recorded = logging_obj.model_call_details["litellm_params"]["metadata"][
            "standard_logging_guardrail_information"
        ]
        costs.append(guardrail_information_cost(recorded))

    (first_cost, second_cost) = costs
    assert second_cost == pytest.approx(2 * first_cost)
    assert shared_metadata == {"tag": "x"}


@pytest.mark.asyncio
async def test_a_redacted_video_poll_still_tells_the_spend_callbacks_the_video_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.batch_utils import ChargeOnceJob, job_to_charge_once
    from litellm.types.videos.main import VideoObject

    class Recorder(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.events: tuple[tuple[dict[str, object], object], ...] = ()

        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            self.events = (*self.events, (dict(kwargs), response_obj))

    recorder: Final = Recorder()
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    logging_obj: Final = LitellmLogging(
        model="custom-video",
        messages=[],
        stream=False,
        call_type="avideo_status",
        start_time=datetime.datetime.now(),
        litellm_call_id="poll-1",
        function_id="poll-1",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        litellm_params={"metadata": {}, "video_id": "video_abc"}, optional_params={}
    )

    await logging_obj.async_success_handler(result=VideoObject(id="video_abc", object="video", status="completed"))

    ((kwargs, response_obj),) = recorder.events
    assert not isinstance(response_obj, VideoObject)
    assert job_to_charge_once(kwargs, response_obj, 0.42) == ChargeOnceJob(kind="video", job_id="video_abc")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("recorded_prompt_tokens", "priced"),
    [(20, False), (None, True)],
    ids=["recorded_charge", "no_recorded_charge"],
)
async def test_a_retrieve_of_an_already_charged_batch_reports_its_recorded_cost_without_pricing_it_again(
    monkeypatch: pytest.MonkeyPatch, recorded_prompt_tokens: int | None, priced: bool
) -> None:
    from litellm.batches.batch_utils import BatchCostUsageResult, RecordedBatchCost
    from litellm.litellm_core_utils import litellm_logging as logging_module
    from litellm.types.utils import LiteLLMBatch, Usage

    class Recorder(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.costs: tuple[object, ...] = ()
            self.metadata: tuple[object, ...] = ()
            self.models: tuple[object, ...] = ()
            self.total_tokens: tuple[object, ...] = ()
            self.request_counts: tuple[object, ...] = ()
            self.cost_splits: tuple[object, ...] = ()

        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            self.costs = (*self.costs, kwargs.get("response_cost"))
            self.metadata = (*self.metadata, kwargs["litellm_params"]["litellm_metadata"])
            self.models = (*self.models, kwargs.get("model"))
            self.total_tokens = (
                *self.total_tokens,
                getattr(getattr(response_obj, "usage", None), "total_tokens", None),
            )
            cost_breakdown: Final = kwargs["standard_logging_object"]["cost_breakdown"]
            self.cost_splits = (*self.cost_splits, (cost_breakdown["input_cost"], cost_breakdown["output_cost"]))
            hidden_params: Final = getattr(response_obj, "_hidden_params", {})
            self.request_counts = (
                *self.request_counts,
                (hidden_params.get("batch_successful_requests"), hidden_params.get("batch_failed_requests")),
            )

    handle_completed_batch: Final = AsyncMock(
        return_value=BatchCostUsageResult(
            cost=0.42,
            usage=Usage(prompt_tokens=20, completion_tokens=18, total_tokens=38),
            models=["gpt-4o-mini"],
            successful_requests=1,
            failed_requests=0,
            prompt_cost=0.1,
            completion_cost=0.32,
        )
    )
    monkeypatch.setattr(logging_module, "handle_completed_batch", handle_completed_batch)
    recorder: Final = Recorder()
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    logging_obj: Final = LitellmLogging(
        model=None,
        messages=[],
        stream=False,
        call_type="aretrieve_batch",
        start_time=datetime.datetime.now(),
        litellm_call_id="retrieve-1",
        function_id="retrieve-1",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        litellm_params={"metadata": {}, "litellm_metadata": {}},
        optional_params={},
        custom_llm_provider="openai",
    )
    if recorded_prompt_tokens is not None:
        logging_obj.recorded_batch_cost = RecordedBatchCost(
            cost=0.42,
            model="gpt-4o-mini",
            prompt_tokens=recorded_prompt_tokens,
            completion_tokens=18,
            total_tokens=38,
            successful_requests=1,
            failed_requests=0,
            prompt_cost=0.1,
            completion_cost=0.32,
        )

    batch_sent_to_the_client: Final = LiteLLMBatch(
        id="batch_abc",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-in",
        object="batch",
        status="completed",
        output_file_id="file-out",
    )
    await logging_obj.async_success_handler(result=batch_sent_to_the_client)

    assert handle_completed_batch.await_count == (1 if priced else 0)
    assert priced or batch_sent_to_the_client.usage is None
    assert priced or "response_cost" not in batch_sent_to_the_client._hidden_params
    assert recorder.costs == (0.42,)
    assert recorder.metadata == ({},), "the recorded cost must stay out of the metadata callbacks receive"
    assert recorder.models == ("gpt-4o-mini",)
    assert recorder.total_tokens == (38,)
    assert recorder.request_counts == ((1, 0),)
    assert recorder.cost_splits == ((0.1, 0.32),)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "output_file_id", "deferred", "charged"),
    [("in_progress", None, True, False), ("completed", "file-out", False, True)],
)
async def test_a_redacted_batch_retrieve_still_tells_the_spend_callbacks_whether_the_batch_cost_is_final(
    monkeypatch: pytest.MonkeyPatch, status: str, output_file_id: str | None, deferred: bool, charged: bool
) -> None:
    from litellm.litellm_core_utils.batch_utils import ChargeOnceJob, defers_batch_cost, job_to_charge_once
    from litellm.types.utils import LiteLLMBatch, Usage

    class Recorder(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.events: tuple[tuple[dict[str, object], object], ...] = ()

        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            self.events = (*self.events, (dict(kwargs), response_obj))

    recorder: Final = Recorder()
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type="aretrieve_batch",
        start_time=datetime.datetime.now(),
        litellm_call_id="retrieve-1",
        function_id="retrieve-1",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(litellm_params={"metadata": {}}, optional_params={})

    await logging_obj.async_success_handler(
        result=LiteLLMBatch(
            id="batch_abc",
            completion_window="24h",
            created_at=1,
            endpoint="/v1/chat/completions",
            input_file_id="file-in",
            object="batch",
            status=status,
            output_file_id=output_file_id,
        ),
        batch_cost=0.42,
        batch_usage=Usage(prompt_tokens=20, completion_tokens=18, total_tokens=38),
        batch_models=["gpt-4o-mini"],
    )

    ((kwargs, response_obj),) = recorder.events
    assert not isinstance(response_obj, LiteLLMBatch)
    assert defers_batch_cost(kwargs, response_obj) is deferred
    assert (
        job_to_charge_once(kwargs, response_obj, 0.42) == ChargeOnceJob(kind="batch", job_id="batch_abc")
    ) is charged


_FAILED_ATTEMPT: Final = (Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500), 0.5)


async def _success_row_cost_after_a_failed_attempt(stash: Callable[[LitellmLogging], None]) -> float:
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="recovered-attempt",
        function_id="recovered-attempt",
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini", user="", optional_params={}, litellm_params={"metadata": {}}, custom_llm_provider="openai"
    )
    stash(logging_obj)
    logging_obj.carry_failed_attempt_usage()
    now: Final = datetime.datetime.now()
    await logging_obj.async_success_handler(
        ModelResponse(model="gpt-4o-mini", usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)),
        now,
        now,
    )
    return logging_obj.model_call_details["standard_logging_object"]["response_cost"]


@pytest.mark.asyncio
async def test_a_recovered_attempt_bills_a_failed_agentic_follow_up_but_not_a_failure_that_logged_its_own_row() -> None:
    own_cost: Final = await _success_row_cost_after_a_failed_attempt(lambda logging_obj: None)
    after_a_dropped_stream: Final = await _success_row_cost_after_a_failed_attempt(
        lambda logging_obj: logging_obj.record_partial_usage_for_failure(*_FAILED_ATTEMPT)
    )
    after_a_failed_follow_up: Final = await _success_row_cost_after_a_failed_attempt(
        lambda logging_obj: logging_obj.record_served_rounds_for_failure((_FAILED_ATTEMPT,))
    )

    assert own_cost > 0
    assert after_a_dropped_stream == pytest.approx(own_cost)
    assert after_a_failed_follow_up == pytest.approx(own_cost + _FAILED_ATTEMPT[1])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "stream", "before_logging"),
    [
        pytest.param("aimage_edit", False, lambda logging_obj, served: None, id="edit"),
        pytest.param(
            "aimage_edit",
            False,
            lambda logging_obj, served: logging_obj.response_cost_calculator(result=served),
            id="edit_already_priced_for_its_response_headers",
        ),
        pytest.param("aimage_generation", True, lambda logging_obj, served: None, id="generation_stream"),
        pytest.param("aimage_edit", True, lambda logging_obj, served: None, id="edit_stream"),
    ],
)
async def test_an_image_served_after_a_billed_failure_sums_the_tokens_of_both_attempts(
    call_type: str, stream: bool, before_logging: Callable[[LitellmLogging, ImageResponse], object]
) -> None:
    logging_obj: Final = LitellmLogging(
        model="gpt-image-2",
        messages=[],
        stream=stream,
        call_type=call_type,
        start_time=time.time(),
        litellm_call_id="recovered-image",
        function_id="recovered-image",
    )
    logging_obj.update_environment_variables(
        model="gpt-image-2", user="", optional_params={}, litellm_params={"metadata": {}}, custom_llm_provider="openai"
    )
    logging_obj.record_served_rounds_for_failure((_FAILED_ATTEMPT,))
    logging_obj.carry_failed_attempt_usage()
    served: Final = ImageResponse(
        created=1,
        data=[],
        usage=ImageUsage(
            input_tokens=9,
            input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=9),
            output_tokens=14,
            total_tokens=23,
        ),
    )
    before_logging(logging_obj, served)
    now: Final = datetime.datetime.now()
    await logging_obj.async_success_handler(served, now, now)

    combined: Final = logging_obj.model_call_details["combined_usage_object"]
    logged: Final = logging_obj.model_call_details["standard_logging_object"]
    assert (combined.prompt_tokens, combined.completion_tokens, combined.total_tokens) == (1009, 514, 1523)
    assert (logged["prompt_tokens"], logged["completion_tokens"], logged["total_tokens"]) == (1009, 514, 1523)


def test_standard_logging_payload_reports_the_per_call_prices_the_request_was_billed_from() -> None:
    """A direct call that sets its own prices is logged at those prices, not at the catalog row's rates."""
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload
    from litellm.litellm_core_utils.per_call_pricing import per_call_model_info

    rates: Final = {"input_cost_per_token": 3e-06, "output_cost_per_token": 7e-06}
    now: Final = datetime_unit_test(2026, 1, 1, 12, 0, 0)
    logging_obj: Final = LitellmLogging(
        model="gpt-5.4-nano",
        messages=[{"role": "user", "content": "Hi"}],
        stream=False,
        call_type="completion",
        start_time=now,
        litellm_call_id="per-call-prices",
        function_id="fn",
    )
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano", user="", optional_params={}, litellm_params=rates, custom_llm_provider="openai"
    )
    logging_obj.set_per_call_pricing(per_call_model_info("gpt-5.4-nano", "openai", rates, "chat"), False)
    response: Final = ModelResponse(
        model="gpt-5.4-nano",
        choices=[litellm.Choices(message=litellm.Message(role="assistant", content="hi"))],
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=6, total_tokens=16),
    )

    payload: Final = get_standard_logging_object_payload(
        kwargs={
            "model": "gpt-5.4-nano",
            "custom_llm_provider": "openai",
            "litellm_params": rates,
            "response_cost": logging_obj.response_cost_calculator(result=response),
        },
        init_response_obj=response,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )

    assert payload is not None
    assert payload["response_cost"] == pytest.approx(10 * 3e-06 + 6 * 7e-06)
    model_map_value: Final = payload["model_map_information"]["model_map_value"]
    assert model_map_value is not None
    assert (model_map_value["input_cost_per_token"], model_map_value["output_cost_per_token"]) == (3e-06, 7e-06)


@pytest.mark.asyncio
async def test_a_response_discarded_after_its_success_log_was_parked_is_billed_once_on_the_serving_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.responses.streaming_iterator import drain_logging_tasks
    from litellm.utils import _schedule_async_success_logging

    class Recorder(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.events: tuple[tuple[dict[str, object], object], ...] = ()

        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            self.events = (*self.events, (dict(kwargs), response_obj))

    recorder: Final = Recorder()
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="refused-then-served",
        function_id="refused-then-served",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini", user="", optional_params={}, litellm_params={"metadata": {}}, custom_llm_provider="openai"
    )
    logging_obj.defer_async_logging = True
    refused: Final = ModelResponse(
        id="refused", model="gpt-4o-mini", usage=Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    )
    served: Final = ModelResponse(
        id="served", model="gpt-4o-mini", usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    )
    now: Final = datetime.datetime.now()

    _schedule_async_success_logging(logging_obj, refused, now, now, is_completion_with_fallbacks=False)
    logging_obj.carry_failed_attempt_usage()
    _schedule_async_success_logging(logging_obj, served, now, now, is_completion_with_fallbacks=False)
    prepared: Final = logging_obj.prepare_response_cost(served, now)
    enqueue: Final = logging_obj.enqueue_deferred_logging
    assert enqueue is not None
    enqueue()
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()

    both_attempts: Final = litellm.completion_cost(refused, model="gpt-4o-mini") + litellm.completion_cost(
        served, model="gpt-4o-mini"
    )
    ((kwargs, response_obj),) = recorder.events
    assert getattr(response_obj, "id", None) == "served"
    assert kwargs["response_cost"] == pytest.approx(both_attempts)
    assert prepared is not None
    assert prepared.amount == pytest.approx(both_attempts)


class _FailureKwargsRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failure_kwargs: asyncio.Queue[dict[str, object]] = asyncio.Queue()

    async def async_log_failure_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self.failure_kwargs.put_nowait(dict(kwargs))


class _EstimateWantingRecorder(_FailureKwargsRecorder):
    wants_failed_prompt_token_estimate = True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("recorder_type", "expects_estimate"),
    [(_FailureKwargsRecorder, False), (_EstimateWantingRecorder, True)],
    ids=["plain_logger_skips_counting", "opted_in_logger_gets_estimate"],
)
async def test_failed_chat_prompt_is_counted_only_for_loggers_that_want_the_estimate(
    monkeypatch: pytest.MonkeyPatch,
    recorder_type: type[_FailureKwargsRecorder],
    expects_estimate: bool,
) -> None:
    for callback_list in ("callbacks", "success_callback", "_async_success_callback", "failure_callback"):
        monkeypatch.setattr(litellm, callback_list, [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    recorder: Final = recorder_type()
    messages: Final = [{"role": "user", "content": "count these prompt words"}]
    logging_obj: Final = LitellmLogging(
        model="hosted_vllm/test-model",
        messages=messages,
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="failed-request-call-id",
        function_id="failed-request-function-id",
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="hosted_vllm/test-model", user="", optional_params={}, litellm_params={}
    )

    await logging_obj.async_failure_handler(
        litellm.Timeout(message="timed out", model="test-model", llm_provider="hosted_vllm"), "tb"
    )

    received: Final = recorder.failure_kwargs.get_nowait()
    expected: Final = {
        FAILED_PROMPT_TOKEN_ESTIMATE_KEY: token_counter(model="hosted_vllm/test-model", messages=messages)
    }
    assert {k: v for k, v in received.items() if k == FAILED_PROMPT_TOKEN_ESTIMATE_KEY} == (
        expected if expects_estimate else {}
    )


_GLOBAL_CALLBACK_LISTS: Final = (
    "callbacks",
    "success_callback",
    "_async_success_callback",
    "failure_callback",
    "_async_failure_callback",
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("registration", "expects_estimate"),
    [
        ("success_callback", False),
        ("_async_success_callback", False),
        ("callbacks", True),
        ("failure_callback", True),
        ("_async_failure_callback", True),
        ("dynamic_failure_callbacks", True),
        ("dynamic_async_failure_callbacks", True),
    ],
)
async def test_failed_chat_prompt_is_counted_only_when_an_opted_in_logger_receives_failures(
    monkeypatch: pytest.MonkeyPatch, registration: str, expects_estimate: bool
) -> None:
    for callback_list in _GLOBAL_CALLBACK_LISTS:
        monkeypatch.setattr(litellm, callback_list, [])
    recorder: Final = _EstimateWantingRecorder()
    if registration in _GLOBAL_CALLBACK_LISTS:
        monkeypatch.setattr(litellm, registration, [recorder])
    counted_prompts: Final[list[object]] = []

    def recording_token_counter(**kwargs: object) -> int:
        counted_prompts.append(kwargs["messages"])
        return 7

    monkeypatch.setattr(litellm_logging, "get_token_counter_new", lambda: recording_token_counter)
    messages: Final = [{"role": "user", "content": "count these prompt words"}]
    logging_obj: Final = LitellmLogging(
        model="hosted_vllm/test-model",
        messages=messages,
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="failed-request-call-id",
        function_id="failed-request-function-id",
        **{registration: [recorder]} if registration.startswith("dynamic_") else {},
    )
    logging_obj.update_environment_variables(
        model="hosted_vllm/test-model", user="", optional_params={}, litellm_params={}
    )

    await logging_obj.async_failure_handler(
        litellm.Timeout(message="timed out", model="test-model", llm_provider="hosted_vllm"), "tb"
    )

    assert counted_prompts == ([messages] if expects_estimate else [])
    assert logging_obj.model_call_details.get(FAILED_PROMPT_TOKEN_ESTIMATE_KEY) == (7 if expects_estimate else None)


class _SpanSeenByCallbacks(CustomLogger):
    """Records the request span a datastore op made inside each hook would report under."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: dict[str, object] = {}
        self.logged = threading.Event()

    def _record(self, hook: str) -> None:
        self.seen[hook] = current_request_parent_otel_span()
        self.logged.set()

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record("success")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record("success")

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record("failure")

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record("failure")


_FIRST_CHUNK: Final[GenericStreamingChunk] = {
    "text": "hel",
    "tool_use": None,
    "is_finished": False,
    "finish_reason": "",
    "usage": None,
    "index": 0,
}


class _BreaksMidStream(CustomLLM):
    def streaming(self, *args, **kwargs) -> Iterator[GenericStreamingChunk]:
        yield _FIRST_CHUNK
        raise CustomLLMError(status_code=500, message="stream broke")

    async def astreaming(self, *args, **kwargs) -> AsyncIterator[GenericStreamingChunk]:
        yield _FIRST_CHUNK
        raise CustomLLMError(status_code=500, message="stream broke")


_SCENARIOS: Final = MappingProxyType(
    {
        "success": {"model": "gpt-4o-mini", "mock_response": "hello"},
        "stream_success": {"model": "gpt-4o-mini", "mock_response": "hello", "stream": True},
        "failure": {"model": "gpt-4o-mini", "mock_response": Exception("provider down")},
        "mid_stream_failure": {"model": "span-probe/broken", "stream": True},
    }
)


async def _sdk_call(*, asynchronous: bool, scenario: str, span: object) -> None:
    request: Final = {
        **_SCENARIOS[scenario],
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {"litellm_parent_otel_span": span},
    }
    with contextlib.suppress(Exception):
        if asynchronous:
            response = await litellm.acompletion(**request)
            if request.get("stream"):
                async for _ in response:
                    pass
            return
        response = litellm.completion(**request)
        if request.get("stream"):
            for _ in response:
                pass


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [True, False], ids=["async", "sync"])
@pytest.mark.parametrize(
    ("scenario", "hook"),
    [
        ("success", "success"),
        ("stream_success", "success"),
        ("failure", "failure"),
        ("mid_stream_failure", "failure"),
    ],
)
async def test_every_callback_runs_under_the_span_an_sdk_caller_passed(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool, scenario: str, hook: str
) -> None:
    """A store op in any callback parents under the caller's span, with no Router scope around the call, after a
    stream ends or breaks, and on the executor threads the sync stream paths dispatch to without the caller's context."""
    span: Final = object()
    logger: Final = _SpanSeenByCallbacks()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "span-probe", "custom_handler": _BreaksMidStream()}]
    )
    monkeypatch.setattr(litellm, "provider_list", list(litellm.provider_list))
    monkeypatch.setattr(litellm, "_custom_providers", [])
    litellm.utils.custom_llm_setup()

    await _sdk_call(asynchronous=asynchronous, scenario=scenario, span=span)
    await asyncio.wait_for(asyncio.to_thread(logger.logged.wait, 10), timeout=10)

    assert (logger.seen.get(hook), current_request_parent_otel_span()) == (span, None)


_PromptResult: TypeAlias = tuple[str, list[AllMessageValues], dict[str, object]]


class _Inert(CustomLoggerV2):
    @on(Hook.provider_request_sent)
    def provider_request_sent(self, view: object, ctx: CallContext[object]) -> None:
        return None

    @on(Hook.provider_response_received)
    def provider_response_received(self, view: object, ctx: CallContext[object]) -> None:
        return None

    @on(Hook.log_prepare)
    def log_prepare(self, view: object, ctx: CallContext[object]) -> None:
        return None

    @on(Hook.attempt_ended)
    def attempt_ended(self, view: object, ctx: CallContext[object]) -> None:
        return None

    @on(Hook.mcp_tool_result)
    def mcp_tool_result(self, view: object, ctx: CallContext[object]) -> None:
        return None


class _Observer(CustomLoggerV2):
    def __init__(self, journal: list[object]) -> None:
        self.journal = journal
        self.done = threading.Event()

    def _note(self) -> None:
        self.journal.append("v2")
        self.done.set()

    @on(Hook.provider_request_sent)
    def provider_request_sent(self, view: object, ctx: CallContext[object]) -> None:
        self._note()

    @on(Hook.provider_response_received)
    def provider_response_received(self, view: object, ctx: CallContext[object]) -> None:
        self._note()

    @on(Hook.attempt_ended, awaited=True)
    async def attempt_ended(self, view: object, ctx: CallContext[object]) -> None:
        self._note()


class _PayloadStamp(CustomLoggerV2):
    def __init__(self) -> None:
        self.seen: list[object] = []

    @on(Hook.log_prepare, reads={Field.standard_logging_payload}, writes={Field.standard_logging_payload})
    async def log_prepare(self, view: object, ctx: CallContext[object]) -> Patch | None:
        payload: Final[object] = getattr(view, "standard_logging_payload", None)
        if not isinstance(payload, dict):
            return None
        self.seen.append(payload.get("stamped_by"))
        return Patch().set(Field.standard_logging_payload, {**payload, "stamped_by": "v2"})


class _ToolGate(CustomLoggerV2):
    def __init__(self, journal: list[object], outcome: Abort | None = None) -> None:
        self.journal = journal
        self.outcome = outcome

    @on(Hook.mcp_tool_result, may_abort=True)
    async def mcp_tool_result(self, view: object, ctx: CallContext[object]) -> Abort | None:
        self.journal.append("v2")
        return self.outcome


class _Entry(CustomLogger):
    def __init__(self, name: str, journal: list[object], error: Exception | None = None) -> None:
        super().__init__()
        self.name = name
        self.journal = journal
        self.error = error
        self.kwargs: list[object] = []

    def _note(self, event: str, detail: object, kwargs: object) -> None:
        self.journal.append((self.name, event, detail))
        self.kwargs.append(kwargs)
        if self.error is not None:
            raise self.error

    def log_pre_api_call(self, model: object, messages: object, kwargs: object) -> None:
        self._note("pre", None, kwargs)

    def log_post_api_call(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        self._note("post", None, kwargs)

    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        self.journal.append((self.name, "hook", getattr(result, "id", None)))
        return {**kwargs, f"hooked_by_{self.name}": True}, ModelResponse(id=self.name)

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        payload: Final = kwargs.get("standard_logging_object")
        self.journal.append((self.name, "hook", payload.get("stamped_by") if isinstance(payload, dict) else None))
        if self.error is not None:
            raise self.error
        if isinstance(payload, dict):
            payload["stamped_by"] = self.name
        return {**kwargs, f"hooked_by_{self.name}": True}, ModelResponse(id=self.name)

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._note("success", getattr(response_obj, "id", None), kwargs)

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._note("success", getattr(response_obj, "id", None), kwargs)

    def log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._note("failure", None, kwargs)

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._note("failure", None, kwargs)

    async def async_post_mcp_tool_call_hook(
        self,
        kwargs: dict[str, object],
        response_obj: MCPPostCallResponseObject,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> MCPPostCallResponseObject | None:
        content: Final = response_obj.mcp_tool_call_response
        self.journal.append((self.name, "mcp", [getattr(item, "text", None) for item in content]))
        response_obj.mcp_tool_call_response = [TextContent(type="text", text=f"{self.name} edit")]
        return response_obj


def _plane_lists(monkeypatch: pytest.MonkeyPatch, **lists: Sequence[object]) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    for name in ("input_callback", "success_callback", "failure_callback"):
        monkeypatch.setattr(litellm, name, list(lists.get(name, ())))
    for name in ("_async_success_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, name, list(lists.get(name, ())))


def _with_inert(callbacks: Sequence[object], inert: bool) -> list[object]:
    return [*callbacks, _Inert()] if inert else list(callbacks)


def _ran(journal: Sequence[object], event: str) -> list[object]:
    return [entry for entry in journal if isinstance(entry, tuple) and entry[1] == event]


def _fire_provider_event(logging_obj: LitellmLogging, hook: Hook) -> None:
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})
    if hook is Hook.provider_request_sent:
        logging_obj.pre_call(input="", api_key="")
    else:
        logging_obj.post_call(original_response="ok", input="", api_key="")


@pytest.mark.parametrize("inert", [False, True])
@pytest.mark.parametrize(
    ("hook", "event"), [(Hook.provider_request_sent, "pre"), (Hook.provider_response_received, "post")]
)
def test_provider_events_reach_every_input_callback_in_order_past_a_failing_one(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, hook: Hook, event: str, inert: bool
) -> None:
    journal: Final[list[object]] = []
    failing: Final = _Entry("failing", journal, error=RuntimeError("logger down"))
    second: Final = _Entry("second", journal)
    _plane_lists(monkeypatch, input_callback=_with_inert([failing, second], inert))

    _fire_provider_event(logging_obj, hook)

    assert journal == [("failing", event, None), ("second", event, None)]
    assert failing.kwargs[0] is logging_obj.model_call_details
    assert second.kwargs[0] is logging_obj.model_call_details


@pytest.mark.parametrize("hook", [Hook.provider_request_sent, Hook.provider_response_received])
def test_a_v2_callback_input_callback_observes_provider_events_after_the_legacy_ones(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, hook: Hook
) -> None:
    journal: Final[list[object]] = []
    observer: Final = _Observer(journal)
    _plane_lists(monkeypatch, input_callback=[_Entry("first", journal), observer, _Entry("second", journal)])

    _fire_provider_event(logging_obj, hook)

    assert observer.done.wait(timeout=30)
    assert [entry[0] if isinstance(entry, tuple) else entry for entry in journal] == ["first", "second", "v2"]


@pytest.mark.parametrize("inert", [False, True])
def test_sync_success_chains_logging_hooks_and_delivers_past_a_failing_logger(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, inert: bool
) -> None:
    journal: Final[list[object]] = []
    function_calls: Final[list[object]] = []

    def function_callback(kwargs: object, response: object, start_time: object, end_time: object) -> None:
        function_calls.append(getattr(response, "id", None))
        journal.append(("function", "success", getattr(response, "id", None)))

    first: Final = _Entry("first", journal)
    failing: Final = _Entry("failing", journal, error=RuntimeError("logger down"))
    last: Final = _Entry("last", journal)
    _plane_lists(monkeypatch, success_callback=_with_inert([first, function_callback, failing, last], inert))
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})
    now: Final = datetime.datetime.now()

    logging_obj.success_handler(result=ModelResponse(id="served"), start_time=now, end_time=now)

    assert _ran(journal, "hook") == [
        ("first", "hook", "served"),
        ("failing", "hook", "first"),
        ("last", "hook", "failing"),
    ]
    assert _ran(journal, "success") == [
        ("first", "success", "last"),
        ("function", "success", "last"),
        ("failing", "success", "last"),
        ("last", "success", "last"),
    ]
    delivered: Final = last.kwargs[0]
    assert isinstance(delivered, dict)
    assert all(delivered.get(f"hooked_by_{name}") for name in ("first", "failing", "last"))
    assert logging_obj.model_call_details.get("hooked_by_last") is True


@pytest.mark.parametrize("inert", [False, True])
async def test_async_success_chains_logging_hooks_past_a_failing_hook_and_delivers_in_order(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, inert: bool
) -> None:
    journal: Final[list[object]] = []

    async def function_callback(kwargs: object, response: object, start_time: object, end_time: object) -> None:
        journal.append(("function", "success", getattr(response, "id", None)))

    first: Final = _Entry("first", journal)
    failing: Final = _Entry("failing", journal, error=RuntimeError("hook down"))
    last: Final = _Entry("last", journal)
    _plane_lists(monkeypatch, _async_success_callback=_with_inert([first, failing, function_callback, last], inert))
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    now: Final = datetime.datetime.now()

    await logging_obj.async_success_handler(result=ModelResponse(id="served"), start_time=now, end_time=now)

    assert [entry[0] for entry in _ran(journal, "hook")] == ["first", "failing", "last"]
    assert _ran(journal, "success") == [
        ("first", "success", "last"),
        ("failing", "success", "last"),
        ("function", "success", "last"),
        ("last", "success", "last"),
    ]
    assert logging_obj.model_call_details.get("hooked_by_first") is True
    assert "hooked_by_failing" not in logging_obj.model_call_details
    assert logging_obj.model_call_details.get("hooked_by_last") is True


async def test_a_v2_callback_between_two_async_logging_hooks_sees_the_first_edit_and_the_second_sees_its_patch(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal: Final[list[object]] = []
    stamp: Final = _PayloadStamp()
    _plane_lists(monkeypatch, _async_success_callback=[_Entry("first", journal), stamp, _Entry("second", journal)])
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    now: Final = datetime.datetime.now()

    await logging_obj.async_success_handler(result=ModelResponse(id="served"), start_time=now, end_time=now)

    assert stamp.seen == ["first"]
    assert _ran(journal, "hook") == [("first", "hook", None), ("second", "hook", "v2")]
    payload: Final[object] = logging_obj.model_call_details["standard_logging_object"]
    assert isinstance(payload, dict)
    assert payload["stamped_by"] == "second"


async def test_an_attempt_ended_v2_callback_between_two_async_loggers_runs_after_both_deliveries(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal: Final[list[object]] = []
    observer: Final = _Observer(journal)
    _plane_lists(monkeypatch, _async_success_callback=[_Entry("first", journal), observer, _Entry("second", journal)])
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    now: Final = datetime.datetime.now()

    await logging_obj.async_success_handler(result=ModelResponse(id="served"), start_time=now, end_time=now)

    assert [
        entry[0] if isinstance(entry, tuple) else entry for entry in journal if entry not in _ran(journal, "hook")
    ] == [
        "first",
        "second",
        "v2",
    ]


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("inert", [False, True])
async def test_failure_handlers_deliver_to_every_callback_in_order_past_a_failing_one(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, use_async: bool, inert: bool
) -> None:
    journal: Final[list[object]] = []
    failing: Final = _Entry("failing", journal, error=RuntimeError("logger down"))
    second: Final = _Entry("second", journal)
    callbacks: Final = _with_inert([failing, second], inert)
    if use_async:
        _plane_lists(monkeypatch, _async_failure_callback=callbacks)
    else:
        _plane_lists(monkeypatch, failure_callback=callbacks)
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})
    error: Final = ValueError("provider failed")

    if use_async:
        await logging_obj.async_failure_handler(error, "trace")
    else:
        await asyncio.to_thread(logging_obj.failure_handler, error, "trace")

    assert journal == [("failing", "failure", None), ("second", "failure", None)]
    assert second.kwargs[0] is logging_obj.model_call_details
    assert logging_obj.model_call_details["exception"] is error


async def test_an_attempt_ended_v2_callback_between_two_async_failure_loggers_runs_after_both(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal: Final[list[object]] = []
    observer: Final = _Observer(journal)
    _plane_lists(monkeypatch, _async_failure_callback=[_Entry("first", journal), observer, _Entry("second", journal)])
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})

    await logging_obj.async_failure_handler(ValueError("provider failed"), "trace")

    assert journal == [("first", "failure", None), ("second", "failure", None), "v2"]


def _tool_result() -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text="original")])


@pytest.mark.parametrize("inert", [False, True])
async def test_mcp_tool_result_callbacks_each_see_the_previous_edit(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, inert: bool
) -> None:
    journal: Final[list[object]] = []
    _plane_lists(
        monkeypatch, success_callback=_with_inert([_Entry("first", journal), _Entry("second", journal)], inert)
    )
    result: Final = _tool_result()
    now: Final = datetime.datetime.now()

    returned: Final = await logging_obj.async_post_mcp_tool_call_hook({}, result, now, now)

    assert returned is result
    assert journal == [("first", "mcp", ["original"]), ("second", "mcp", ["first edit"])]
    assert [getattr(item, "text", None) for item in result.content] == ["second edit"]


async def test_an_mcp_tool_result_v2_callback_between_two_loggers_runs_between_them_and_its_abort_stops_the_rest(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal: Final[list[object]] = []
    _plane_lists(
        monkeypatch, success_callback=[_Entry("first", journal), _ToolGate(journal), _Entry("second", journal)]
    )
    now: Final = datetime.datetime.now()

    await logging_obj.async_post_mcp_tool_call_hook({}, _tool_result(), now, now)

    assert journal == [("first", "mcp", ["original"]), "v2", ("second", "mcp", ["first edit"])]
    abort: Final = Abort(status=403, message="tool result blocked")
    journal.clear()
    _plane_lists(
        monkeypatch, success_callback=[_Entry("first", journal), _ToolGate(journal, abort), _Entry("second", journal)]
    )

    with pytest.raises(V2Outcome) as raised:
        await logging_obj.async_post_mcp_tool_call_hook({}, _tool_result(), now, now)

    assert raised.value.outcome is abort
    assert journal == [("first", "mcp", ["original"]), "v2"]


class _PromptManager(CustomLogger):
    def __init__(self, resolved: _PromptResult, error: Exception | None = None) -> None:
        super().__init__()
        self.resolved = resolved
        self.error = error
        self.prompt_ids: list[str | None] = []

    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> _PromptResult:
        self.prompt_ids.append(prompt_id)
        if self.error is not None:
            raise self.error
        return self.resolved

    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: LitellmLogging,
        prompt_spec: PromptSpec | None = None,
        tools: list[dict[str, object]] | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> _PromptResult:
        return self.get_chat_completion_prompt(
            model, messages, non_default_params, prompt_id, prompt_variables, dynamic_callback_params
        )


async def _resolve_prompt(logging_obj: LitellmLogging, manager: CustomLogger, use_async: bool) -> _PromptResult:
    messages: Final[list[AllMessageValues]] = [{"role": "user", "content": "raw"}]
    if use_async:
        return await logging_obj.async_get_chat_completion_prompt(
            model="requested-model",
            messages=messages,
            non_default_params={},
            prompt_variables=None,
            prompt_id="greeting",
            prompt_management_logger=manager,
        )
    return await asyncio.to_thread(
        logging_obj.get_chat_completion_prompt,
        model="requested-model",
        messages=messages,
        non_default_params={},
        prompt_variables=None,
        prompt_id="greeting",
        prompt_management_logger=manager,
    )


@pytest.mark.parametrize("use_async", [False, True])
async def test_prompt_resolve_returns_the_managers_prompt_unchanged(
    logging_obj: LitellmLogging, use_async: bool
) -> None:
    resolved: Final[_PromptResult] = ("rendered-model", [{"role": "system", "content": "rendered"}], {"seed": 1})
    manager: Final = _PromptManager(resolved)

    model, messages, params = await _resolve_prompt(logging_obj, manager, use_async)

    assert model == resolved[0]
    assert messages is resolved[1]
    assert params is resolved[2]
    assert logging_obj.messages is resolved[1]
    assert manager.prompt_ids == ["greeting"]


@pytest.mark.parametrize("use_async", [False, True])
async def test_prompt_resolve_propagates_the_managers_error(logging_obj: LitellmLogging, use_async: bool) -> None:
    error: Final = LookupError("unknown prompt")

    with pytest.raises(LookupError) as raised:
        await _resolve_prompt(logging_obj, _PromptManager(("m", [], {}), error), use_async)

    assert raised.value is error


class _EndedRecorder(CustomLoggerV2):
    def __init__(self, journal: list[object]) -> None:
        self.journal = journal
        self.done = threading.Event()

    @on(Hook.attempt_ended, awaited=True)
    async def attempt_ended(self, view: object, ctx: CallContext[object]) -> None:
        self.journal.append("v2")
        self.done.set()


async def test_a_v2_callback_in_litellm_callbacks_gets_attempt_ended_after_an_acompletion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal: Final[list[object]] = []
    recorder: Final = _EndedRecorder(journal)
    _plane_lists(monkeypatch)
    monkeypatch.setattr(litellm, "callbacks", [_Entry("legacy", journal), recorder])

    _ = await litellm.acompletion(model="gpt-4o", messages=[{"role": "user", "content": "hi"}], mock_response="ok")

    assert await asyncio.to_thread(recorder.done.wait, 30)
    assert recorder in litellm._async_success_callback
    assert recorder in litellm._async_failure_callback
    successes: Final = _ran(journal, "success")
    assert [entry[0] if entry in successes else entry for entry in journal if entry == "v2" or entry in successes] == [
        "legacy",
        "v2",
    ]


class _AttemptReader(CustomLoggerV2):
    def __init__(self) -> None:
        self.seen: list[tuple[CallFacts | None, object, object, object, object]] = []
        self.done = threading.Event()

    @on(
        Hook.attempt_ended,
        reads={Field.outcome, Field.usage, Field.log_id, Field.standard_logging_payload_ref},
        awaited=True,
    )
    async def attempt_ended(self, view: object, ctx: CallContext[object]) -> None:
        self.seen.append(
            (
                ctx.call,
                getattr(view, "outcome", None),
                getattr(view, "usage", None),
                getattr(view, "log_id", None),
                getattr(view, "standard_logging_payload_ref", None),
            )
        )
        self.done.set()


async def test_an_unscoped_acompletion_hands_attempt_ended_call_facts_and_derived_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader: Final = _AttemptReader()
    _plane_lists(monkeypatch)
    monkeypatch.setattr(litellm, "callbacks", [reader])

    response: Final = await litellm.acompletion(
        model="gpt-4o", messages=[{"role": "user", "content": "hi"}], mock_response="ok"
    )

    assert await asyncio.to_thread(reader.done.wait, 30)
    call, outcome, usage, log_id, payload = reader.seen[0]
    assert isinstance(call, CallFacts)
    assert call.target.model == "gpt-4o"
    assert call.target.provider == "openai"
    assert call.kind.synchronous is False
    assert call.timing.end is not None and call.timing.end >= call.timing.start
    assert outcome is V2RecordOutcome.success
    assert isinstance(usage, V2Usage)
    assert usage.response == V2UsageRecord(
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        total_tokens=response.usage.total_tokens,
    )
    assert isinstance(payload, dict)
    assert log_id == payload["id"] == response.id
    assert payload["model"] == "gpt-4o"


class _IdentityReader(CustomLoggerV2):
    def __init__(self, call_id: str) -> None:
        self.call_id = call_id
        self.seen: list[tuple[object, object]] = []
        self.done = threading.Event()

    @on(Hook.attempt_ended, reads={Field.logged_key_identity, Field.key_identity}, awaited=True)
    async def attempt_ended(self, view: object, ctx: CallContext[object]) -> None:
        if ctx.call is None or ctx.call.ids.call_id != self.call_id:
            return
        self.seen.append((getattr(view, "logged_key_identity", None), getattr(view, "key_identity", None)))
        self.done.set()


async def test_an_sdk_call_hands_attempt_ended_the_key_identity_its_logged_metadata_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader: Final = _IdentityReader("identity-call")
    _plane_lists(monkeypatch)
    monkeypatch.setattr(litellm, "callbacks", [reader])

    _ = await litellm.acompletion(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="ok",
        litellm_call_id="identity-call",
        user="end-user-body",
        metadata={"user_api_key_team_id": 7, "user_api_key_alias": "sdk-key", "user_api_key_end_user_id": "eu-1"},
    )

    assert await asyncio.to_thread(reader.done.wait, 30)
    logged, request_time = reader.seen[0]
    assert logged == V2LoggedKeyIdentity(
        metadata_kind=V2MetadataKind.mapping,
        team_id=7,
        key_alias="sdk-key",
        end_user_id="eu-1",
        request_user="end-user-body",
        cost_tracking_end_user_id="eu-1",
    )
    assert request_time is None


class _BrokenStamp(CustomLoggerV2):
    def __init__(self, journal: list[object], outcome: Exception | Abort) -> None:
        self.journal = journal
        self.outcome = outcome

    @on(Hook.log_prepare, reads={Field.standard_logging_payload}, writes={Field.standard_logging_payload})
    async def log_prepare(self, view: object, ctx: CallContext[object]) -> Abort | None:
        self.journal.append("v2")
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.mark.parametrize("outcome", [KeyError("stamped_by"), Abort(status=403, message="no")])
async def test_a_failing_v2_log_prepare_writer_is_contained_and_async_success_still_reaches_every_logger(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, outcome: Exception | Abort
) -> None:
    journal: Final[list[object]] = []
    recorder: Final = _EndedRecorder(journal)
    _plane_lists(
        monkeypatch,
        _async_success_callback=[
            _Entry("first", journal),
            _BrokenStamp(journal, outcome),
            recorder,
            _Entry("last", journal),
        ],
    )
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    now: Final = datetime.datetime.now(datetime.timezone.utc)

    await logging_obj.async_success_handler(result=ModelResponse(id="served"), start_time=now, end_time=now)

    assert [entry[0] for entry in _ran(journal, "hook")] == ["first", "last"]
    assert [entry[0] for entry in _ran(journal, "success")] == ["first", "last"]
    assert journal.count("v2") == 2
    assert recorder.done.is_set()


def _sync_success(logging_obj: LitellmLogging) -> None:
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    logging_obj.success_handler(result=ModelResponse(id="served"), start_time=now, end_time=now)


def test_a_v2_log_prepare_writer_and_an_awaited_v2_run_inline_on_a_sync_success_between_legacy_loggers(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal: Final[list[object]] = []
    stamp: Final = _PayloadStamp()
    recorder: Final = _EndedRecorder(journal)
    _plane_lists(monkeypatch, success_callback=[_Entry("first", journal), stamp, recorder, _Entry("last", journal)])

    _sync_success(logging_obj)

    assert len(stamp.seen) == 1
    assert [
        entry[0] if isinstance(entry, tuple) else entry for entry in journal if entry not in _ran(journal, "hook")
    ] == [
        "first",
        "last",
        "v2",
    ]
    payload: Final[object] = logging_obj.model_call_details["standard_logging_object"]
    assert isinstance(payload, dict)
    assert payload["stamped_by"] == "v2"


async def test_a_sync_success_on_a_running_loop_still_delivers_legacy_loggers_and_hands_v2_writers_off_path(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal: Final[list[object]] = []
    stamp: Final = _PayloadStamp()
    recorder: Final = _EndedRecorder(journal)
    _plane_lists(monkeypatch, success_callback=[_Entry("first", journal), stamp, recorder, _Entry("last", journal)])

    _sync_success(logging_obj)
    ran_inline: Final = list(stamp.seen)
    sink: Final = get_dispatcher().sink
    assert isinstance(sink, InProcessSink)
    await sink.drain()

    assert [entry[0] for entry in _ran(journal, "success")] == ["first", "last"]
    assert recorder.done.is_set()
    assert (ran_inline, stamp.seen) == ([], [None])
    payload: Final[object] = logging_obj.model_call_details["standard_logging_object"]
    assert isinstance(payload, dict)
    assert "stamped_by" not in payload


class _AwaitedSent(CustomLoggerV2):
    def __init__(self, journal: list[object]) -> None:
        self.journal = journal
        self.done = threading.Event()

    @on(Hook.provider_request_sent, awaited=True)
    async def provider_request_sent(self, view: object, ctx: CallContext[object]) -> None:
        self.journal.append("v2")
        self.done.set()


@pytest.mark.parametrize("on_loop", [False, True])
async def test_an_awaited_v2_provider_request_sent_subscriber_keeps_every_legacy_log_pre_api_call(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, on_loop: bool
) -> None:
    journal: Final[list[object]] = []
    sent: Final = _AwaitedSent(journal)
    _plane_lists(monkeypatch, input_callback=[_Entry("first", journal), sent, _Entry("last", journal)])

    if on_loop:
        _fire_provider_event(logging_obj, Hook.provider_request_sent)
    else:
        await asyncio.to_thread(_fire_provider_event, logging_obj, Hook.provider_request_sent)

    assert await asyncio.to_thread(sent.done.wait, 30)
    assert [entry[0] if isinstance(entry, tuple) else entry for entry in journal] == ["first", "last", "v2"]


class _NoLogObserver(_EndedRecorder):
    selection = Selection(name="no_log_observer", honors_no_log=True)


@pytest.mark.parametrize("bound", [False, True])
async def test_a_no_log_request_skips_a_v2_observer_that_honors_no_log(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, bound: bool
) -> None:
    journal: Final[list[object]] = []
    observer: Final = _NoLogObserver(journal)
    _plane_lists(monkeypatch, _async_success_callback=[_Entry("legacy", journal), observer])
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={"acompletion": True, "no-log": True}, optional_params={})
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    logging_obj.start_time = now
    if bound:
        logging_obj.v2_scope = get_dispatcher().open_scope(RequestSelection(no_log=True))

    await logging_obj.async_success_handler(result=ModelResponse(id="served"), start_time=now, end_time=now)

    assert _ran(journal, "success") == []
    assert "v2" not in journal


@pytest.mark.parametrize("scope_bound_by_the_proxy", [True, False], ids=["proxy-route", "route-without-a-v2-scope"])
async def test_redact_mode_still_skips_a_v2_observer_that_honors_no_log_for_a_no_log_request(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch, scope_bound_by_the_proxy: bool
) -> None:
    from litellm.proxy.litellm_pre_call_utils import bind_v2_request_scope

    monkeypatch.setattr(litellm, "no_log_mode", "redact")
    journal: Final[list[object]] = []
    observer: Final = _NoLogObserver(journal)
    _plane_lists(monkeypatch, _async_success_callback=[_Entry("legacy", journal), observer])
    logging_obj.stream = False
    rewritten: Final = {
        "no-log": False,
        "turn_off_message_logging": True,
        "proxy_server_request": {"body": {"no-log": True}},
    }
    logging_obj.update_environment_variables(litellm_params={"acompletion": True, **rewritten}, optional_params={})
    now: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    logging_obj.start_time = now
    if scope_bound_by_the_proxy:
        _ = contextvars.copy_context().run(
            bind_v2_request_scope, {**rewritten, "litellm_logging_obj": logging_obj}, UserAPIKeyAuth(), {}
        )

    await logging_obj.async_success_handler(result=ModelResponse(id="served"), start_time=now, end_time=now)

    assert (len(_ran(journal, "success")), "v2" in journal) == (1, False)


async def test_a_logged_request_still_reaches_a_v2_observer_that_honors_no_log(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal: Final[list[object]] = []
    observer: Final = _NoLogObserver(journal)
    _plane_lists(monkeypatch, _async_success_callback=[observer])
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={"acompletion": True}, optional_params={})
    now: Final = datetime.datetime.now(datetime.timezone.utc)

    await logging_obj.async_success_handler(result=ModelResponse(id="served"), start_time=now, end_time=now)

    assert journal == ["v2"]


class _CallerOptOutObserver(_EndedRecorder):
    selection = Selection(name="opt_out_observer", opt_out_by=frozenset({OptOutBy.admin, OptOutBy.caller}))


@pytest.mark.parametrize(
    ("source", "allowed", "expected"),
    [("header", True, []), ("key", True, []), ("header", False, ["v2"]), ("key", False, ["v2"])],
)
async def test_a_caller_opt_out_without_a_bound_scope_skips_a_v2_observer_as_should_run_callback_would(
    logging_obj: LitellmLogging,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    allowed: bool,
    expected: list[object],
) -> None:
    journal: Final[list[object]] = []
    _plane_lists(monkeypatch, _async_success_callback=[_CallerOptOutObserver(journal)])
    monkeypatch.setattr(litellm, "allow_dynamic_callback_disabling", allowed)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    logging_obj.stream = False
    headers: Final = {"x-litellm-disable-callbacks": "Opt_Out_Observer"} if source == "header" else {}
    logging_obj.standard_callback_dynamic_params = (
        {"litellm_disabled_callbacks": ["opt_out_observer"]} if source == "key" else {}
    )
    logging_obj.update_environment_variables(
        litellm_params={"acompletion": True, "proxy_server_request": {"headers": headers}}, optional_params={}
    )
    now: Final = datetime.datetime.now(datetime.timezone.utc)

    await logging_obj.async_success_handler(result=ModelResponse(id="served"), start_time=now, end_time=now)

    assert journal == expected


async def test_a_v2_attempt_ended_subscriber_gets_one_failure_when_both_failure_handlers_run(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal: Final[list[object]] = []
    recorder: Final = _EndedRecorder(journal)
    _plane_lists(
        monkeypatch,
        failure_callback=[_Entry("sync", journal), recorder],
        _async_failure_callback=[_Entry("async", journal), recorder],
    )
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})
    error: Final = ValueError("tool failed")

    await asyncio.to_thread(logging_obj.failure_handler, error, "trace")
    await logging_obj.async_failure_handler(error, "trace")

    assert journal == [("sync", "failure", None), "v2", ("async", "failure", None)]


def _record_off_path(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    submitted: Final[list[str]] = []

    def submit(self: InProcessSink, delivery: Coroutine[object, object, None]) -> None:
        submitted.append(delivery.__qualname__)
        delivery.close()

    monkeypatch.setattr(InProcessSink, "submit", submit)
    return submitted


async def test_mcp_failure_logging_on_the_loop_delivers_an_awaited_v2_attempt_ended_once_and_inline(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal: Final[list[object]] = []
    recorder: Final = _EndedRecorder(journal)
    _plane_lists(
        monkeypatch,
        failure_callback=[_Entry("sync", journal), recorder],
        _async_failure_callback=[_Entry("async", journal), recorder],
    )
    submitted: Final = _record_off_path(monkeypatch)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", types.SimpleNamespace(proxy_logging_obj=None))
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})

    started: Final = datetime.datetime.now()  # noqa: DTZ005  # the MCP path's naive start time

    await fire_mcp_tool_call_failure_logging(logging_obj, ValueError("tool failed"), started, None, {})

    assert journal == [("sync", "failure", None), ("async", "failure", None), "v2"]
    assert submitted == []


async def test_a_sync_failure_on_the_loop_alone_still_delivers_v2_attempt_ended_off_path_once(
    logging_obj: LitellmLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal: Final[list[object]] = []
    recorder: Final = _EndedRecorder(journal)
    _plane_lists(
        monkeypatch,
        failure_callback=[_Entry("sync", journal), recorder],
        _async_failure_callback=[_Entry("async", journal), recorder],
    )
    submitted: Final = _record_off_path(monkeypatch)
    logging_obj.stream = False
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})
    error: Final = ValueError("tool failed")

    logging_obj.failure_handler(error, "trace")
    await logging_obj.async_failure_handler(error, "trace")

    assert journal == [("sync", "failure", None), ("async", "failure", None)]
    assert submitted == ["RequestScope._deliver_off_path"]


_LITELLM_PARAMS_RECORD: Final = TypeAdapter(dict[str, object])


class _ProviderLogs(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final[asyncio.Queue[Mapping[str, object]]] = asyncio.Queue()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.logged.put_nowait(kwargs)

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.logged.put_nowait(kwargs)

    async def next_providers(self) -> tuple[object, object]:
        logged: Final = await asyncio.wait_for(self.logged.get(), timeout=10)
        return _providers_in(logged)


def _providers_in(logged: Mapping[str, object]) -> tuple[object, object]:
    params: Final = _LITELLM_PARAMS_RECORD.validate_python(logged["litellm_params"])
    return logged.get("custom_llm_provider"), params.get("custom_llm_provider")


@dataclass(frozen=True, slots=True)
class _EndpointCall:
    name: str
    provider: str
    reply: httpx.Response
    call: Callable[[], Awaitable[object]]


_PROVIDER_TEST_KEY: Final = "test-key"
_PROVIDER_TEST_USAGE: Final = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
_PROVIDER_TEST_IMAGE: Final = {"created": 1, "data": [{"url": "https://example.com/image.png"}]}
_ENDPOINT_CALLS: Final = (
    _EndpointCall(
        "embeddings",
        "openai",
        httpx.Response(
            200,
            json={
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
                "usage": _PROVIDER_TEST_USAGE,
            },
        ),
        lambda: litellm.aembedding(model="text-embedding-3-small", input="hi", api_key=_PROVIDER_TEST_KEY),
    ),
    _EndpointCall(
        "image_generation",
        "openai",
        httpx.Response(200, json=_PROVIDER_TEST_IMAGE),
        lambda: litellm.aimage_generation(model="gpt-image-1", prompt="draw", api_key=_PROVIDER_TEST_KEY),
    ),
    _EndpointCall(
        "image_edit",
        "openai",
        httpx.Response(200, json=_PROVIDER_TEST_IMAGE),
        lambda: litellm.aimage_edit(
            model="gpt-image-1", image=BytesIO(b"image"), prompt="edit", api_key=_PROVIDER_TEST_KEY
        ),
    ),
    _EndpointCall(
        "speech",
        "openai",
        httpx.Response(200, content=b"audio", headers={"content-type": "audio/mpeg"}),
        lambda: litellm.aspeech(model="tts-1", input="hi", voice="alloy", api_key=_PROVIDER_TEST_KEY),
    ),
    _EndpointCall(
        "transcription",
        "openai",
        httpx.Response(200, json={"text": "hi"}),
        lambda: litellm.atranscription(model="whisper-1", file=("audio.wav", b"audio"), api_key=_PROVIDER_TEST_KEY),
    ),
    _EndpointCall(
        "moderation",
        "openai",
        httpx.Response(
            200,
            json={
                "id": "modr",
                "model": "omni-moderation-latest",
                "results": [{"flagged": False, "categories": {}, "category_scores": {}}],
            },
        ),
        lambda: litellm.amoderation(input="hi", model="omni-moderation-latest", api_key=_PROVIDER_TEST_KEY),
    ),
    _EndpointCall(
        "rerank",
        "cohere",
        httpx.Response(
            200,
            json={
                "id": "rerank",
                "results": [{"index": 0, "relevance_score": 0.5}],
                "meta": {"billed_units": {"search_units": 1}},
            },
        ),
        lambda: litellm.arerank(
            model="cohere/rerank-english-v3.0", query="q", documents=["d"], api_key=_PROVIDER_TEST_KEY
        ),
    ),
    _EndpointCall(
        "search",
        "tavily",
        httpx.Response(
            200,
            json={"query": "q", "results": [{"title": "t", "url": "https://example.com", "content": "c", "score": 1}]},
        ),
        lambda: litellm.asearch(query="q", search_provider="tavily", api_key=_PROVIDER_TEST_KEY),
    ),
    _EndpointCall(
        "responses",
        "openai",
        httpx.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gpt-4o-mini",
                "output": [],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        ),
        lambda: litellm.aresponses(model="gpt-4o-mini", input="hi", api_key=_PROVIDER_TEST_KEY),
    ),
    _EndpointCall(
        "anthropic_messages",
        "anthropic",
        httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ),
        lambda: python_anthropic_messages(
            model="anthropic/claude-sonnet-4-5",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
            api_key=_PROVIDER_TEST_KEY,
        ),
    ),
    _EndpointCall(
        "generate_content",
        "gemini",
        httpx.Response(
            200,
            json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        ),
        lambda: litellm.google_genai.agenerate_content(
            model="gemini/gemini-2.5-flash", contents="hi", api_key=_PROVIDER_TEST_KEY
        ),
    ),
    _EndpointCall(
        "vector_store_search",
        "openai",
        httpx.Response(
            200,
            json={
                "object": "vector_store.search_results.page",
                "search_query": ["q"],
                "data": [],
                "has_more": False,
                "next_page": None,
            },
        ),
        lambda: vector_store_search(vector_store_id="vs_1", query="q", api_key=_PROVIDER_TEST_KEY),
    ),
    _EndpointCall(
        "video_generation",
        "openai",
        httpx.Response(
            200, json={"id": "video_1", "object": "video", "status": "queued", "created_at": 1, "model": "sora-2"}
        ),
        lambda: litellm.avideo_generation(model="sora-2", prompt="p", api_key=_PROVIDER_TEST_KEY),
    ),
)


@pytest.fixture
def provider_logs(monkeypatch: pytest.MonkeyPatch) -> _ProviderLogs:
    logs: Final = _ProviderLogs()
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [logs])
    monkeypatch.setattr(litellm, "_async_success_callback", [logs])
    monkeypatch.setattr(litellm, "_async_failure_callback", [logs])
    litellm.in_memory_llm_clients_cache.flush_cache()
    return logs


@pytest.mark.parametrize("endpoint", _ENDPOINT_CALLS, ids=[endpoint.name for endpoint in _ENDPOINT_CALLS])
async def test_a_successful_call_logs_its_provider_in_both_fields(
    endpoint: _EndpointCall, provider_logs: _ProviderLogs, respx_mock: respx.MockRouter
) -> None:
    respx_mock.route().mock(return_value=endpoint.reply)

    await endpoint.call()

    assert await provider_logs.next_providers() == (endpoint.provider, endpoint.provider)


@pytest.mark.parametrize("endpoint", _ENDPOINT_CALLS, ids=[endpoint.name for endpoint in _ENDPOINT_CALLS])
async def test_a_refused_call_logs_its_provider_in_both_fields(
    endpoint: _EndpointCall, provider_logs: _ProviderLogs, respx_mock: respx.MockRouter
) -> None:
    respx_mock.route().mock(
        return_value=httpx.Response(400, json={"error": {"message": "refused", "type": "invalid_request_error"}})
    )

    with pytest.raises(OpenAIBadRequestError):
        await endpoint.call()

    assert await provider_logs.next_providers() == (endpoint.provider, endpoint.provider)


def _logged_providers(logging_obj: LitellmLogging) -> tuple[object, object]:
    logged: Final[Mapping[str, object]] = logging_obj.model_call_details
    return _providers_in(logged)


def test_an_empty_provider_never_replaces_a_resolved_one(logging_obj: LitellmLogging) -> None:
    logging_obj.update_environment_variables(litellm_params={}, optional_params={}, custom_llm_provider="openai")

    logging_obj.update_environment_variables(
        litellm_params={"custom_llm_provider": None}, optional_params={}, custom_llm_provider=None
    )

    assert _logged_providers(logging_obj) == ("openai", "openai")
    assert logging_obj.custom_llm_provider == "openai"


def test_an_empty_request_value_keeps_the_provider_the_caller_passed(logging_obj: LitellmLogging) -> None:
    logging_obj.update_environment_variables(litellm_params={"custom_llm_provider": "azure"}, optional_params={})

    logging_obj.update_environment_variables(litellm_params={"custom_llm_provider": None}, optional_params={})

    assert _logged_providers(logging_obj)[1] == "azure"


def test_the_resolved_provider_wins_over_the_requested_one(logging_obj: LitellmLogging) -> None:
    logging_obj.update_environment_variables(
        litellm_params={"custom_llm_provider": "azure/responses"}, optional_params={}, custom_llm_provider="azure"
    )

    assert _logged_providers(logging_obj) == ("azure", "azure")


def test_a_requested_provider_does_not_become_the_billed_provider(logging_obj: LitellmLogging) -> None:
    logging_obj.update_environment_variables(litellm_params={"custom_llm_provider": "openai"}, optional_params={})

    assert _logged_providers(logging_obj) == (None, "openai")


@pytest.mark.parametrize("outcome", ["success", "failure"])
async def test_a_provider_set_after_setup_reaches_callbacks_in_both_fields(
    outcome: str, logging_obj: LitellmLogging, provider_logs: _ProviderLogs
) -> None:
    request_params: Final[dict[str, object]] = {"metadata": {}}
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})
    logging_obj.model_call_details["litellm_params"] = request_params
    logging_obj.model_call_details["custom_llm_provider"] = "cohere"

    if outcome == "success":
        await logging_obj.async_success_handler(ModelResponse())
    else:
        await logging_obj.async_failure_handler(ValueError("upstream failed"), "trace")

    assert await provider_logs.next_providers() == ("cohere", "cohere")
    assert request_params == {"metadata": {}}


def test_standard_logging_and_spend_logs_record_fireworks_served_model():
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    now: Final = datetime_unit_test(2026, 1, 1, tzinfo=datetime.timezone.utc)
    response: Final = ModelResponse(
        id="chatcmpl-auto-1",
        model="auto",
        usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
    )
    response.hidden_params = {
        "additional_headers": {
            "llm_provider-x-firerouter-served-model": "glm-5p3-flash",
        }
    }
    logging_obj: Final = LitellmLogging(
        model="accounts/fireworks/routers/auto",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=now,
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    kwargs: Final = {
        "model": "accounts/fireworks/routers/auto",
        "custom_llm_provider": "fireworks_ai",
        "call_type": "completion",
        "response_cost": 0.0042,
        "litellm_call_id": "call-1",
        "litellm_params": {
            "metadata": {
                "model_group": "auto",
                "user_api_key_hash": "key-hash-1",
                "user_api_key_user_id": "dev-1",
                "user_api_key_team_id": "team-1",
            }
        },
    }

    slp: Final = get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj=response,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )
    assert slp is not None
    assert slp["model"] == "glm-5p3-flash"
    assert slp["model_group"] == "auto"
    assert slp["response_cost"] == 0.0042

    spend_payload: Final = get_logging_payload(
        kwargs={**kwargs, "standard_logging_object": slp},
        response_obj=response,
        start_time=now,
        end_time=now,
    )
    assert spend_payload["model"] == "glm-5p3-flash"
    assert spend_payload["model_group"] == "auto"
    assert spend_payload["spend"] == 0.0042


def test_non_fireworks_provider_ignores_firerouter_served_model_header():
    now: Final = datetime_unit_test(2026, 1, 1, tzinfo=datetime.timezone.utc)
    response: Final = ModelResponse(
        id="chatcmpl-openai-1",
        model="gpt-4o",
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    response.hidden_params = {"additional_headers": {"llm_provider-x-firerouter-served-model": "spoofed-model"}}
    logging_obj: Final = LitellmLogging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=now,
        litellm_call_id="call-2",
        function_id="fn-2",
    )
    slp: Final = get_standard_logging_object_payload(
        kwargs={
            "model": "gpt-4o",
            "custom_llm_provider": "openai",
            "call_type": "completion",
            "litellm_call_id": "call-2",
            "litellm_params": {"metadata": {"model_group": "gpt-4o"}},
        },
        init_response_obj=response,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )
    assert slp is not None
    assert slp["model"] == "gpt-4o"


def test_guardrail_logging_content_snapshot_detects_message_or_result_change():
    before: Final = LitellmLogging._guardrail_logging_content_snapshot(
        {"messages": [{"role": "user", "content": "raw"}]},
        "ok",
    )
    same: Final = LitellmLogging._guardrail_logging_content_snapshot(
        {"messages": [{"role": "user", "content": "raw"}]},
        "ok",
    )
    redacted: Final = LitellmLogging._guardrail_logging_content_snapshot(
        {"messages": [{"role": "user", "content": "[REDACTED]"}]},
        "ok",
    )
    assert before == same
    assert before != redacted


def test_recorded_guardrail_count_reads_metadata_entries_and_ignores_invalid_inputs():
    assert LitellmLogging._recorded_guardrail_count(None) == 0
    assert LitellmLogging._recorded_guardrail_count({"metadata": {}}) == 0
    assert (
        LitellmLogging._recorded_guardrail_count(
            {
                "metadata": {
                    "standard_logging_guardrail_information": [
                        {"guardrail_name": "g1"},
                        {"guardrail_name": "g2"},
                    ]
                }
            }
        )
        == 2
    )


def test_emit_guardrail_action_metrics_handles_missing_proxy_extra_and_records_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
):
    from prometheus_client import REGISTRY

    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.integrations.prometheus import PrometheusLogger

    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]
        REGISTRY.unregister(collector)

    guardrail: Final = CustomGuardrail(guardrail_name="logging-masker")
    request_data: Final = {
        "metadata": {"user_api_key_team_alias": "platform-eng"},
    }
    labels: Final = {
        "guardrail_name": "logging-masker",
        "action": "masked",
        "team_alias": "platform-eng",
        "hook_type": "logging_only",
    }

    monkeypatch.setattr(litellm, "callbacks", [])
    LitellmLogging._emit_guardrail_action_metrics(
        callback=guardrail,
        hook_type="logging_only",
        request_data=request_data,
        recorded_before=0,
        status="success",
        exc=None,
        content_modified=True,
    )

    prom_logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [prom_logger])

    with monkeypatch.context() as missing_proxy_ctx:
        missing_proxy_ctx.setitem(sys.modules, "litellm.proxy.utils", None)
        LitellmLogging._emit_guardrail_action_metrics(
            callback=guardrail,
            hook_type="logging_only",
            request_data=request_data,
            recorded_before=0,
            status="success",
            exc=None,
            content_modified=True,
        )

    assert REGISTRY.get_sample_value("litellm_guardrail_actions_total", labels) is None

    LitellmLogging._emit_guardrail_action_metrics(
        callback=guardrail,
        hook_type="logging_only",
        request_data=request_data,
        recorded_before=0,
        status="success",
        exc=None,
        content_modified=True,
    )

    assert REGISTRY.get_sample_value("litellm_guardrail_actions_total", labels) == 1.0


def test_record_recovered_provider_errors_survives_uncopyable_retried_body(logging_obj: Logging) -> None:
    from pydantic import BaseModel, ConfigDict, PrivateAttr

    class _UncopyableMessage(BaseModel):
        model_config = ConfigDict(frozen=True)
        role: str = "user"
        content: str = "hi"
        _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    uncopyable_msg: Final = _UncopyableMessage()
    retried_body: Final[dict[str, object]] = {"model": "claude-sonnet-4-6", "messages": [uncopyable_msg]}
    error: Final = {
        "attempt": 1,
        "status_code": 400,
        "trigger": "thinking_strip",
        "error_type": "invalid_request_error",
        "error_message": "thinking not supported",
    }

    logging_obj.record_recovered_provider_errors([error], retried_request_body=retried_body)

    recorded_body: Final = logging_obj.model_call_details["retried_request_body"]
    assert recorded_body == retried_body
    assert recorded_body is not retried_body
    assert recorded_body["messages"][0] is uncopyable_msg
    assert logging_obj.recovered_provider_errors == [error]


def test_preserving_original_request_for_retry_survives_uncopyable_messages(logging_obj: Logging) -> None:
    from pydantic import BaseModel, ConfigDict, PrivateAttr

    class _UncopyableMessage(BaseModel):
        model_config = ConfigDict(frozen=True)
        role: str = "user"
        content: str = "hi"
        _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    uncopyable_msg: Final = _UncopyableMessage()
    original_messages: Final[list[object]] = [uncopyable_msg]
    original_body: Final[dict[str, object]] = {
        "model": "claude-sonnet-4-6",
        "thinking": {"type": "enabled"},
        "messages": original_messages,
    }
    retried_body: Final[dict[str, object]] = {
        "model": "claude-sonnet-4-6",
        "messages": [uncopyable_msg],
    }
    error: Final = {
        "attempt": 1,
        "status_code": 400,
        "trigger": "thinking_strip",
        "error_type": "invalid_request_error",
        "error_message": "thinking not supported",
    }

    logging_obj.pre_call(
        input=original_messages,
        api_key="",
        additional_args={"complete_input_dict": original_body},
    )
    with logging_obj.preserving_original_request_for_retry():
        original_body.pop("thinking")
        logging_obj.pre_call(
            input=retried_body["messages"],
            api_key="",
            additional_args={"complete_input_dict": retried_body},
        )
        logging_obj.record_recovered_provider_errors([error])

    logging_obj.post_call(
        input=retried_body["messages"],
        api_key="",
        original_response={"id": "msg_1"},
        additional_args={"complete_input_dict": retried_body},
    )

    assert logging_obj.model_call_details["log_event_type"] == "post_api_call"
    preserved_body: Final = logging_obj.model_call_details["additional_args"]["complete_input_dict"]
    assert preserved_body["thinking"] == {"type": "enabled"}
    assert preserved_body["messages"][0] is uncopyable_msg
    recorded_retried: Final = logging_obj.model_call_details["retried_request_body"]
    assert "thinking" not in recorded_retried
    assert recorded_retried["messages"][0] is uncopyable_msg
    assert logging_obj.model_call_details["recovered_provider_errors"] == [error]


def _systemone_logging_obj() -> LitellmLogging:
    logging_obj: Final = LitellmLogging(
        model="gpt-6-luna",
        messages=[{"role": "user", "content": "state"}],
        stream=False,
        call_type="asystemone",
        start_time=time.time(),
        litellm_call_id="systemone-cache-usage",
        function_id="systemone-cache-usage",
    )
    logging_obj.update_environment_variables(
        model="gpt-6-luna", user="", optional_params={}, litellm_params={"metadata": {}}, custom_llm_provider="openai"
    )
    return logging_obj


def _systemone_cached_response() -> DecisionsResponse:
    return DecisionsResponse(
        model="gpt-6-luna",
        answers={},
        usage=DecisionsUsage.model_validate(
            {
                "input_tokens": 6437,
                "output_tokens": 0,
                "cached_tokens": 6284,
                "cache_write_tokens": 153,
                "provider_field": "kept",
            }
        ),
    )


def test_systemone_cache_tokens_reach_the_standard_logging_payload() -> None:
    now: Final = datetime.datetime.now()

    payload: Final = get_standard_logging_object_payload(
        kwargs={"call_type": "asystemone", "litellm_params": {"metadata": {}}},
        init_response_obj=_systemone_cached_response(),
        start_time=now,
        end_time=now,
        logging_obj=_systemone_logging_obj(),
        status="success",
    )

    assert payload is not None
    details: Final = payload["metadata"]["usage_object"]["prompt_tokens_details"]
    assert (payload["prompt_tokens"], details["cached_tokens"], details["cache_write_tokens"]) == (6437, 6284, 153)
    assert payload["metadata"]["usage_object"]["provider_field"] == "kept"


def test_systemone_cache_tokens_reach_the_prepared_cost_usage_the_proxy_records() -> None:
    prepared: Final = _systemone_logging_obj().prepare_response_cost(
        _systemone_cached_response(), datetime.datetime.now(datetime.timezone.utc)
    )

    assert prepared is not None
    details: Final = prepared.usage.prompt_tokens_details
    assert details is not None
    assert (prepared.usage.prompt_tokens, details.cached_tokens, details.cache_write_tokens) == (6437, 6284, 153)


def test_error_information_preserves_azure_responses_content_filter_provider_specific_fields() -> None:
    import json

    from litellm.litellm_core_utils.exception_mapping_utils import exception_type
    from litellm.litellm_core_utils.provider_error_fields import relayed_provider_specific_fields
    from litellm.llms.azure.responses.transformation import AzureOpenAIResponsesAPIConfig
    from litellm.llms.base_llm.chat.transformation import RelayOnlyBodyLLMException

    azure_body: Final[dict[str, object]] = {
        "error": {
            "message": "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.",
            "type": "invalid_request_error",
            "param": "prompt",
            "code": "content_filter",
            "innererror": {
                "code": "ContentFiltered",
                "content_filter_result": {
                    "jailbreak": {"filtered": True, "detected": True},
                    "hate": {"filtered": False, "severity": "safe"},
                },
            },
            "content_filters": [
                {
                    "blocked": True,
                    "source_type": "prompt",
                    "content_filter_results": {
                        "jailbreak": {"filtered": True, "detected": True},
                    },
                }
            ],
        }
    }
    with pytest.raises(RelayOnlyBodyLLMException) as raw_exc_info:
        AzureOpenAIResponsesAPIConfig().get_error_class(
            error_message=json.dumps(azure_body),
            status_code=400,
            headers={"apim-request-id": "azure-req-12042"},
        )
    with pytest.raises(litellm.ContentPolicyViolationError) as mapped_exc_info:
        exception_type(
            model="azure/gpt-4o",
            original_exception=raw_exc_info.value,
            custom_llm_provider="azure",
            completion_kwargs={},
        )
    mapped: Final = mapped_exc_info.value

    error_info: Final = StandardLoggingPayloadSetup.get_error_information(original_exception=mapped)
    assert error_info.get("provider_specific_fields") == relayed_provider_specific_fields(mapped)
    provider_fields: Final = error_info["provider_specific_fields"]
    assert isinstance(provider_fields, Mapping)
    assert provider_fields["innererror"] == azure_body["error"]["innererror"]
    azure_error: Final = provider_fields["azure_error"]
    assert isinstance(azure_error, Mapping)
    assert azure_error["content_filters"] == azure_body["error"]["content_filters"]

    plain_info: Final = StandardLoggingPayloadSetup.get_error_information(
        original_exception=ValueError("plain validation failure")
    )
    assert "provider_specific_fields" not in plain_info


def test_error_information_tolerates_non_string_keys_and_non_dict_mapping_body() -> None:
    from types import MappingProxyType

    class _NonStringKeyBodyError(Exception):
        def __init__(self) -> None:
            super().__init__("non-string-key")
            self.body = {1: "bad"}
            self.provider_specific_fields = {2: "also-bad"}

    class _MappingProxyBodyError(Exception):
        def __init__(self) -> None:
            from litellm.constants import PROVIDER_ERROR_BODY_ATTRIBUTE

            super().__init__("proxy-body")
            self.body = MappingProxyType({"message": "ignored"})
            setattr(
                self,
                PROVIDER_ERROR_BODY_ATTRIBUTE,
                {"message": "filtered", "innererror": {"code": "ContentFiltered"}},
            )

    non_str_info: Final = StandardLoggingPayloadSetup.get_error_information(original_exception=_NonStringKeyBodyError())
    assert "provider_specific_fields" not in non_str_info

    fallback_info: Final = StandardLoggingPayloadSetup.get_error_information(
        original_exception=_MappingProxyBodyError()
    )
    assert fallback_info.get("provider_specific_fields") == {"innererror": {"code": "ContentFiltered"}}
