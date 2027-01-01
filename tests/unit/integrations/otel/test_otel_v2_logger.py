"""Tests for the V2 ``OpenTelemetryV2`` CustomLogger adapter.

Exercises the callback surface the existing call sites use: the LLM-call span
opened at the ``pre_call`` boundary and closed at async success/failure, service
hooks, proxy SERVER span lifecycle (start + setters), parent-context resolution
(ambient context), and Baggage promotion onto child spans.
"""

import ast
import asyncio
import contextlib
import contextvars
import json
import logging
import os
import re
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, NoReturn
from unittest.mock import patch

import httpx
import openai
import pytest
from fastapi import HTTPException

pytest.importorskip("opentelemetry")

from opentelemetry import baggage, trace  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from opentelemetry.context import attach  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from opentelemetry.sdk.trace import ReadableSpan  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)
from opentelemetry.trace import INVALID_SPAN, SpanKind  # noqa: E402
from opentelemetry.trace.status import StatusCode  # noqa: E402

import litellm  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from litellm._internal_context import (  # noqa: E402
    in_post_response_phase,
    post_response_phase,
    service_target,
)
from litellm.caching.caching import DualCache  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from litellm.constants import (  # noqa: E402
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL,
    SESSION_ID_GENERATED_METADATA_KEY,
)
from litellm.exceptions import InternalServerError, NotFoundError, RateLimitError  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.otel import (  # noqa: E402
    DEFAULT_BAGGAGE_METADATA_KEYS,
    GenAI,
    LiteLLM,
    OpenTelemetryV2Config,
)
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.integrations.otel.logger import OpenTelemetryV2  # noqa: E402
from litellm.litellm_core_utils.litellm_logging import UsageObservation  # noqa: E402
from litellm.integrations.otel.model.config import CaptureMessageContent, ExporterOwner, ExporterSpec  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from litellm.integrations.otel.model.destination import OtelDestination  # noqa: E402
from litellm.integrations.otel.model.spans import (  # noqa: E402
    LITELLM_PROXY_REQUEST_SPAN_NAME,
    SpanRole,
)
from litellm.integrations.otel.model.utils import to_ns, to_seconds  # noqa: E402
from litellm.integrations.otel.plumbing import providers  # noqa: E402
from litellm.integrations.otel.plumbing.context import (  # noqa: E402
    request_trace_scope,
    reset_mcp_message_trace_carrier,
    reset_request_disabled_backends,
    reset_mcp_message_transport_span,
    set_mcp_message_trace_carrier,
    set_mcp_message_transport_span,
    set_request_destinations,
    set_request_disabled_backends,
    set_request_root_span,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from litellm.proxy._types import ProxyException, UserAPIKeyAuth  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from litellm.proxy.request_auth_context import (  # noqa: E402
    REQUEST_AUTH,
    RequestAuthSlot,
    capture_request_auth,
    set_request_auth,
)
from litellm.proxy.utils import ProxyLogging  # noqa: E402  # imported after the importorskip guard so the module skips without opentelemetry
from litellm.types.utils import AUTOROUTER_CLASSIFIER_CALL_ORIGIN  # noqa: E402

# --------------------------------------------------------------------------- #
#  Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _reset_request_root_span():
    """Clear the request-root-span anchor around every test.

    In production each request runs in its own asyncio task whose context is a
    fresh copy, so the anchor never leaks between requests. The test process
    shares one context, so reset it explicitly to keep tests order-independent.
    """
    from litellm.integrations.otel.plumbing import context as _otel_context

    _otel_context._request_root_span.set(None)
    _otel_context._mcp_message_trace_carrier.set(None)
    _otel_context._mcp_message_transport_span.set(None)
    yield
    _otel_context._request_root_span.set(None)
    _otel_context._mcp_message_trace_carrier.set(None)
    _otel_context._mcp_message_transport_span.set(None)


def _payload(**overrides):
    payload = {
        "call_type": "acompletion",
        "custom_llm_provider": "openai",
        "model": "gpt-4o",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "stream": False,
        "model_parameters": {"temperature": 0.7, "max_tokens": 256},
        "response": {
            "id": "resp_1",
            "model": "gpt-4o-2024",
            "choices": [{"finish_reason": "stop"}],
        },
        "metadata": {
            "team_id": "t1",
            "team_alias": "team one",
            "user_api_key_hash": "hsh",
        },
        "api_base": "https://api.openai.com:443/v1",
        "status": "success",
        "litellm_call_id": "call_1",
        "response_cost": 0.002,
        "hidden_params": {},
    }
    payload.update(overrides)
    return payload


def _kwargs(payload=None):
    return {
        # ``litellm_call_id`` (here carried inside the payload) correlates the
        # pre_call boundary with the close callback — the carrier is keyed by it.
        "standard_logging_object": payload if payload is not None else _payload(),
        "litellm_params": {"metadata": {}},
    }


def _logger(legacy_compat=True, team_metadata_keys=None, *, config: OpenTelemetryV2Config | None = None):
    cfg = config or OpenTelemetryV2Config(
        exporter="in_memory",
        legacy_compat=legacy_compat,
        baggage_team_metadata_keys=team_metadata_keys or [],
    )
    exporter = InMemorySpanExporter()
    tracer_provider = providers.build_tracer_provider(cfg, exporter=exporter)
    return OpenTelemetryV2(config=cfg, tracer_provider=tracer_provider), exporter


def _emit_llm(logger, kwargs=None, *, ambient=None, fail=False):
    """Drive the real boundary flow: open at ``pre_call`` then close at the async
    callback. ``ambient``, if given, is the span that is the active OTel context
    while ``pre_call`` runs (the server span) so the LLM span parents to it."""
    if kwargs is None:
        kwargs = _kwargs()
    payload = kwargs.get("standard_logging_object") or {}
    with trace.use_span(ambient, end_on_exit=False) if ambient is not None else contextlib.nullcontext():
        logger.log_pre_api_call(model=payload.get("model"), messages=[], kwargs=kwargs)
    hook = logger.async_log_failure_event if fail else logger.async_log_success_event
    asyncio.run(hook(kwargs, None, None, None))
    return kwargs


# --------------------------------------------------------------------------- #
#  Time helpers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("call_metadata", "in_baggage", "expected"),
    [
        ({"user.id": "named-in-call"}, "in-baggage", "named-in-call"),
        ({}, "in-baggage", "in-baggage"),
        ({}, None, None),
    ],
    ids=["the-call-wins", "baggage-when-the-call-names-nobody", "neither"],
)
def test_an_sdk_call_names_its_user_in_the_call_or_in_the_baggage_around_it(
    monkeypatch: pytest.MonkeyPatch, call_metadata: dict[str, str], in_baggage: str | None, expected: str | None
) -> None:
    exporter: Final = InMemorySpanExporter()
    monkeypatch.setitem(providers._EXPORTER_FACTORIES, "sdk_mixpanel", lambda _spec: exporter)
    cfg: Final = OpenTelemetryV2Config(
        mapper_names=["genai", "mixpanel"],
        exporters=[ExporterSpec(kind="sdk_mixpanel", owner=ExporterOwner.MIXPANEL)],
    )
    logger: Final = OpenTelemetryV2(
        config=cfg, tracer_provider=providers.build_tracer_provider(cfg, use_simple_processor=True)
    )

    def emit() -> None:
        if in_baggage is not None:
            attach(baggage.set_baggage("user.id", in_baggage))
        _emit_llm(logger, {**_kwargs(), "litellm_params": {"metadata": call_metadata}})

    contextvars.copy_context().run(emit)

    model_calls: Final = [span for span in exporter.get_finished_spans() if "gen_ai.operation.name" in span.attributes]
    assert [span.attributes.get("user.id") for span in model_calls] == [expected]


def test_to_ns_handles_datetime_and_float():
    dt = datetime(2026, 5, 26, 12, 0, 0, tzinfo=timezone.utc)
    assert to_ns(dt) == int(dt.timestamp() * 1e9)
    assert to_ns(1.5) == 1_500_000_000
    assert to_ns(None) is None
    assert to_ns(True) is None  # bool is rejected — not a real epoch value


def test_to_seconds_parses_string_formats():
    assert to_seconds("2026-05-26 12:00:00.123") is not None
    assert to_seconds("2026-05-26 12:00:00") is not None
    assert to_seconds("nonsense") is None
    assert to_seconds(None) is None
    assert to_seconds(1.5) == 1.5


# --------------------------------------------------------------------------- #
#  LLM-call callbacks
# --------------------------------------------------------------------------- #


def test_async_log_success_event_emits_llm_call_span():
    logger, exporter = _logger()
    _emit_llm(logger)
    (span,) = exporter.get_finished_spans()
    assert span.name == "chat gpt-4o"
    assert span.kind is SpanKind.CLIENT
    assert span.attributes[GenAI.OPERATION_NAME] == "chat"
    assert span.attributes[GenAI.REQUEST_MODEL] == "gpt-4o"
    assert span.attributes[LiteLLM.CALL_ID] == "call_1"
    assert not any(key.startswith("litellm.routing.") for key in span.attributes)
    # Success leaves status UNSET (semconv default), not forced OK.
    assert span.status.status_code is StatusCode.UNSET


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("boundary", [True, False])
@pytest.mark.parametrize(
    ("enabled", "model_group", "expected"),
    [
        (True, "support-bot", ("gpt-4o-mini", "support-bot")),
        (True, None, ("gpt-4o-mini", None)),
        (False, "support-bot", ("support-bot", None)),
    ],
    ids=["on", "on-without-a-group", "off"],
)
def test_provider_model_as_request_model_moves_the_group_to_its_own_attribute(
    fail: bool, boundary: bool, enabled: bool, model_group: str | None, expected: tuple[str, str | None]
) -> None:
    logger, exporter = _logger(
        config=OpenTelemetryV2Config(exporter="in_memory", provider_model_as_request_model=enabled)
    )
    payload: Final = _payload(model="openai/gpt-4o-mini", model_group=model_group)
    kwargs: Final = {**_kwargs(payload), "model": "gpt-4o-mini", "api_call_start_time": datetime.now(timezone.utc)}
    ambient: Final = logger.tracer.start_span("server") if boundary else None

    _emit_llm(logger, kwargs, ambient=ambient, fail=fail)

    (span,) = exporter.get_finished_spans()
    assert (span.attributes[GenAI.REQUEST_MODEL], span.attributes.get("litellm.model_group")) == expected
    assert span.name == f"chat {model_group or 'openai/gpt-4o-mini'}"
    assert span.attributes[LiteLLM.PROVIDER_MODEL] == "openai/gpt-4o-mini"


def test_provider_model_as_request_model_drops_the_prefix_a_sync_cache_hit_logs() -> None:
    logger, exporter = _logger(config=OpenTelemetryV2Config(exporter="in_memory", provider_model_as_request_model=True))
    kwargs: Final = {
        **_kwargs(_payload(model="openai/gpt-4o-mini", model_group=None, cache_hit=True)),
        "model": "openai/gpt-4o-mini",
        "litellm_params": {"custom_llm_provider": "openai", "acompletion": False},
    }

    _emit_llm(logger, kwargs, ambient=None)

    (span,) = exporter.get_finished_spans()
    assert span.attributes[GenAI.REQUEST_MODEL] == "gpt-4o-mini"


def test_provider_model_as_request_model_keeps_the_known_name_of_a_failed_pass_through_call() -> None:
    logger, exporter = _logger(config=OpenTelemetryV2Config(exporter="in_memory", provider_model_as_request_model=True))
    kwargs: Final = {
        **_kwargs(_payload(model="unknown", model_group="gemini-2.5-pro")),
        "model": "unknown",
        "api_call_start_time": datetime.now(timezone.utc),
    }

    _emit_llm(logger, kwargs, ambient=None, fail=True)

    (span,) = exporter.get_finished_spans()
    assert span.attributes[GenAI.REQUEST_MODEL] == "gemini-2.5-pro"


@pytest.mark.parametrize(
    ("url", "body", "expected"),
    [
        ("https://api.anthropic.com/v1/messages", {"model": "claude-haiku-4-5"}, "claude-haiku-4-5"),
        ("https://google.test/v1beta/models/gemini-flash-latest:generateContent", {}, "gemini-flash-latest"),
        ("https://google.test/v1beta/models/gemini-flash-latest:x?alt=sse", {"model": "other"}, "gemini-flash-latest"),
        ("https://google.test/v1beta/models/gemini-flash-latest:x/", {"model": "other"}, "gemini-flash-latest"),
        ("https://custom.test/v1/chat", {"model": "models/foo"}, "models/foo"),
        ("https://google.test/v1/publishers/anthropic/models/count-tokens:rawPredict", {"model": "claude"}, "claude"),
        ("https://azure.test/openai/deployments/my-dep/chat/completions?api-version=1", {}, "my-dep"),
        ("https://azure.test/openai/deployments/my-dep/chat/completions", {"model": "gpt-4o"}, "my-dep"),
        ("https://openai.test/v1/models/ft:gpt-4o-mini:org::abc", {}, "served-model"),
        ("https://custom.test/models/nova-lite-v1:0/chat?ref=/models/other:y", {"model": "nova"}, "nova"),
        ("https://foundry.test/models/chat/completions", {}, "served-model"),
        ("https://foundry.test/models/chat/completions", None, "served-model"),
    ],
    ids=[
        "body",
        "google-url",
        "google-url-over-body",
        "google-url-trailing-slash",
        "prefix-on-another-host",
        "vertex-count-tokens",
        "azure-url",
        "azure-url-over-body",
        "fine-tuned-model-lookup",
        "colon-in-another-host",
        "no-model-sent",
        "no-body",
    ],
)
def test_provider_model_as_request_model_reports_the_model_a_pass_through_call_sent(
    url: str, body: dict[str, str] | None, expected: str
) -> None:
    logger, exporter = _logger(config=OpenTelemetryV2Config(exporter="in_memory", provider_model_as_request_model=True))
    kwargs: Final = {
        **_kwargs(_payload(model="served-model", model_group="requested-group")),
        "model": "served-model",
        "passthrough_logging_payload": {"url": url, "request_body": body},
    }

    _emit_llm(logger, kwargs, ambient=None)

    (span,) = exporter.get_finished_spans()
    assert span.attributes[GenAI.REQUEST_MODEL] == expected


def test_provider_model_as_request_model_drops_the_models_prefix_a_gemini_body_carries() -> None:
    logger, exporter = _logger(config=OpenTelemetryV2Config(exporter="in_memory", provider_model_as_request_model=True))
    kwargs: Final = {
        **_kwargs(_payload(model="served-model", model_group="requested-group")),
        "model": "served-model",
        "custom_llm_provider": "gemini",
        "passthrough_logging_payload": {
            "url": "https://google.test/v1beta/interactions",
            "request_body": {"model": "models/gemini-flash-latest"},
        },
    }

    _emit_llm(logger, kwargs, ambient=None)

    (span,) = exporter.get_finished_spans()
    assert span.attributes[GenAI.REQUEST_MODEL] == "gemini-flash-latest"


@pytest.mark.parametrize(
    ("yaml_settings", "expected"),
    [
        ({}, True),
        ({"provider_model_as_request_model": False}, False),
        ({"LITELLM_OTEL_PROVIDER_MODEL_AS_REQUEST_MODEL": "false"}, False),
    ],
    ids=["yaml-unset", "yaml-key", "yaml-env-name"],
)
def test_otel_callback_applies_yaml_provider_model_setting_to_reused_preset(
    monkeypatch: pytest.MonkeyPatch, yaml_settings: dict[str, object], expected: bool
) -> None:
    import litellm
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.litellm_core_utils import litellm_logging

    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("LITELLM_OTEL_PROVIDER_MODEL_AS_REQUEST_MODEL", "true")
    monkeypatch.setattr(litellm, "callback_settings", {"otel": yaml_settings})
    preset, _ = _logger()
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [preset])
    is_otel_v2_enabled.cache_clear()
    try:
        logger: Final = litellm_logging.init_custom_logger_compatible_class_at_startup("otel", None, None)
    finally:
        is_otel_v2_enabled.cache_clear()

    assert logger is preset
    assert preset.config.provider_model_as_request_model is expected


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("legacy_compat", [False, True])
def test_routing_diagnostics_reach_llm_spans_without_promoting_prompt_text(fail: bool, legacy_compat: bool) -> None:
    logger, exporter = _logger(legacy_compat=legacy_compat)
    decision: Final = {
        "router_model_name": "auto-router",
        "router_type": "complexity",
        "router_config_id": "definition-1",
        "router_config_updated_at": "2026-10-06T00:00:00Z",
        "router_config_fingerprint": "definition-hash",
        "routed_model": "answer",
        "cause": "heuristic",
        "score": 0.25,
        "classifier_cost": 0.001,
        "classifier_failure_reason": "timeout",
        "classifier_error_type": "TimeoutError",
        "classifier_input_budget_tokens": 24576,
        "classifier_input_tokens": 23000,
        "classifier_input_count_method": "estimated_tokens",
        "classifier_input_truncated": True,
        "classifier_input_budget_status": "truncated",
        "escalated": False,
    }
    payload: Final = _payload(
        metadata={
            "routing_decision": {
                **decision,
                "signals": ["private prompt"],
                "matched_keyword": "private prompt",
                "escalation_keyword": "private prompt",
                "classifier_crux": "private prompt",
                "tier_litellm_params": {"api_key": "private key"},
                "classifier_probabilities": {"easy": 0.25},
                "unknown_field": "private config",
                "tier_label": {"invalid": "scalar field"},
            }
        },
        status="failure" if fail else "success",
    )
    _emit_llm(logger, _kwargs(payload), fail=fail)
    (span,) = exporter.get_finished_spans()
    actual: Final = {key: value for key, value in span.attributes.items() if key.startswith("litellm.routing.")}
    assert actual == {f"litellm.routing.{key}": value for key, value in decision.items()}
    assert isinstance(actual["litellm.routing.score"], float)
    assert actual["litellm.routing.escalated"] is False


@pytest.mark.parametrize("decision", ["custom", 42, ["custom"]])
def test_malformed_routing_metadata_preserves_the_completed_llm_span(decision: object) -> None:
    logger, exporter = _logger()
    _emit_llm(logger, _kwargs(_payload(metadata={"routing_decision": decision})))
    (span,) = exporter.get_finished_spans()
    assert span.attributes[GenAI.REQUEST_MODEL] == "gpt-4o"
    assert span.attributes[LiteLLM.CALL_ID] == "call_1"
    assert not any(key.startswith("litellm.routing.") for key in span.attributes)


def test_llm_call_span_carries_the_callers_conversation_id():
    logger, exporter = _logger()
    kwargs = {**_kwargs(), "litellm_params": {"litellm_session_id": "conv-42", "metadata": {}}}
    _emit_llm(logger, kwargs)
    (span,) = exporter.get_finished_spans()
    assert span.attributes[GenAI.CONVERSATION_ID] == "conv-42"


def test_llm_call_span_without_a_caller_session_has_no_conversation_id():
    """The proxy stamps ``metadata.trace_id`` with the OTel trace id and
    ``get_litellm_params`` back-fills ``litellm_session_id`` from it."""
    logger, exporter = _logger()
    otel_trace_id = "6ca5745ef6780d958f62925747f7a5ee"
    kwargs = {
        **_kwargs(payload=_payload(trace_id=otel_trace_id)),
        "litellm_trace_id": otel_trace_id,
        "litellm_params": {
            "litellm_session_id": otel_trace_id,
            "litellm_trace_id": otel_trace_id,
            "metadata": {"trace_id": otel_trace_id},
        },
    }
    _emit_llm(logger, kwargs)
    (span,) = exporter.get_finished_spans()
    assert GenAI.CONVERSATION_ID not in span.attributes


def test_llm_call_span_keeps_the_header_session_when_the_proxy_generated_a_body_one():
    """``missing_session_id: generate`` mints a body session and marks it, but the
    caller's ``langfuse_session_id`` header is still their conversation."""
    logger, exporter = _logger()
    kwargs = {
        **_kwargs(),
        "litellm_params": {
            "litellm_session_id": "minted-by-proxy",
            "metadata": {"session_id": "minted-by-proxy", SESSION_ID_GENERATED_METADATA_KEY: True},
            "proxy_server_request": {"headers": {"langfuse_session_id": "conv-header"}},
        },
    }
    _emit_llm(logger, kwargs)
    (span,) = exporter.get_finished_spans()
    assert span.attributes[GenAI.CONVERSATION_ID] == "conv-header"


def test_replayed_llm_call_span_does_not_take_the_payloads_session_id():
    """``/callback_logs`` replays a finished payload whose ``litellm_params`` hold
    only key metadata; a session minted under ``missing_session_id: generate``
    lands there without its marker, so ``payload.session_id`` is never trusted."""
    logger, exporter = _logger()
    kwargs = {
        **_kwargs(payload=_payload(session_id="minted-then-replayed", trace_id="minted-then-replayed")),
        "litellm_params": {"metadata": {"user_api_key_hash": "hsh"}},
    }
    _emit_llm(logger, kwargs)
    (span,) = exporter.get_finished_spans()
    assert GenAI.CONVERSATION_ID not in span.attributes


def test_streaming_span_carries_time_to_first_chunk():
    logger, exporter = _logger()
    kwargs = {
        **_kwargs(payload=_payload(stream=True)),
        "optional_params": {"stream": True},
        "api_call_start_time": datetime(2026, 5, 26, 12, 0, 0, tzinfo=timezone.utc),
        "completion_start_time": datetime(2026, 5, 26, 12, 0, 0, 750000, tzinfo=timezone.utc),
    }
    _emit_llm(logger, kwargs)
    (span,) = exporter.get_finished_spans()
    assert span.attributes[GenAI.RESPONSE_TIME_TO_FIRST_CHUNK] == pytest.approx(0.75)


def test_llm_call_span_reports_the_server_spans_route():
    """``litellm.request.route`` is the anchored server span's own ``http.route``,
    so an operator can group LLM spans by endpoint without joining to the parent."""
    logger, exporter = _logger()
    root = logger.tracer.start_span("POST /engines/{model:path}/chat/completions")
    root.set_attribute("http.route", "/engines/{model:path}/chat/completions")
    set_request_root_span(root)

    _emit_llm(logger, ambient=root)
    root.end()

    llm_span = next(s for s in exporter.get_finished_spans() if s.kind is SpanKind.CLIENT)
    assert llm_span.attributes[LiteLLM.REQUEST_ROUTE] == "/engines/{model:path}/chat/completions"


def test_llm_call_span_omits_the_route_without_a_server_span():
    """An SDK call has no server span, so the key is absent rather than empty."""
    logger, exporter = _logger()
    _emit_llm(logger)
    (span,) = exporter.get_finished_spans()
    assert LiteLLM.REQUEST_ROUTE not in span.attributes


def test_failed_llm_call_span_reports_the_server_spans_route():
    """The failure leg builds the same span data, so an errored call is still
    attributable to the endpoint it came in on."""
    logger, exporter = _logger()
    root = logger.tracer.start_span("POST /v1/responses/{response_id}")
    root.set_attribute("http.route", "/v1/responses/{response_id}")
    set_request_root_span(root)

    _emit_llm(logger, ambient=root, fail=True)
    root.end()

    llm_span = next(s for s in exporter.get_finished_spans() if s.kind is SpanKind.CLIENT)
    assert llm_span.attributes[LiteLLM.REQUEST_ROUTE] == "/v1/responses/{response_id}"


def test_deferred_llm_call_span_reports_the_server_spans_route():
    """``pre_call`` driven from a thread pool sees no recordable parent, so the span
    is created in the close callback instead. That branch has to carry the route
    too, and it can: the worker context still holds the anchor."""
    logger, exporter = _logger()
    root = logger.tracer.start_span("POST /v1/messages")
    root.set_attribute("http.route", "/v1/messages")
    set_request_root_span(root)

    # no ``ambient``: pre_call runs with no recordable span active, which is what
    # defers creation to the close callback
    _emit_llm(logger)
    root.end()

    llm_span = next(s for s in exporter.get_finished_spans() if s.kind is SpanKind.CLIENT)
    assert llm_span.attributes[LiteLLM.REQUEST_ROUTE] == "/v1/messages"


def test_non_streaming_span_has_no_time_to_first_chunk():
    logger, exporter = _logger()
    kwargs = {
        **_kwargs(),
        "optional_params": {},
        "api_call_start_time": datetime(2026, 5, 26, 12, 0, 0, tzinfo=timezone.utc),
        "completion_start_time": datetime(2026, 5, 26, 12, 0, 5, tzinfo=timezone.utc),
    }
    _emit_llm(logger, kwargs)
    (span,) = exporter.get_finished_spans()
    assert GenAI.RESPONSE_TIME_TO_FIRST_CHUNK not in span.attributes


def test_streaming_span_without_timing_omits_time_to_first_chunk():
    logger, exporter = _logger()
    kwargs = {
        **_kwargs(payload=_payload(stream=True)),
        "optional_params": {"stream": True},
    }
    _emit_llm(logger, kwargs)
    (span,) = exporter.get_finished_spans()
    assert GenAI.RESPONSE_TIME_TO_FIRST_CHUNK not in span.attributes


def test_async_log_failure_event_marks_error_status():
    logger, exporter = _logger()
    payload = _payload(
        status="failure",
        error_information={"error_class": "RateLimitError", "error_message": "429"},
    )
    _emit_llm(logger, _kwargs(payload=payload), fail=True)
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "RateLimitError"


@pytest.mark.parametrize("boundary", [True, False])
def test_retried_call_emits_distinct_failure_spans_with_each_destination(boundary: bool) -> None:
    logger, exporter = _logger()
    root: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, "test root")
    for index in range(3):
        start: Final = 100.0 + index
        kwargs: Final = {
            **_kwargs(
                _payload(
                    status="failure",
                    api_base=f"https://region-{index}.example/v1",
                    error_information={"error_class": "ServiceUnavailableError", "error_message": f"outage-{index}"},
                )
            ),
            "api_call_start_time": start,
        }
        if boundary:
            with trace.use_span(root, end_on_exit=False):
                logger.log_pre_api_call("gpt-4o", [], kwargs)
        asyncio.run(logger.async_log_failure_event(kwargs, None, start, start + 0.5))
        asyncio.run(logger.async_log_failure_event(kwargs, None, start, start + 0.5))
    spans: Final = exporter.get_finished_spans()
    assert len(spans) == 3
    assert len({s.context.span_id for s in spans}) == 3
    assert [s.attributes["server.address"] for s in spans] == [f"region-{i}.example" for i in range(3)]
    assert [s.attributes["error.message"] for s in spans] == [f"outage-{i}" for i in range(3)]
    assert all(s.status.status_code is StatusCode.ERROR for s in spans)
    success_start: Final = 104.0
    success_kwargs: Final = {**_kwargs(), "api_call_start_time": success_start}
    with trace.use_span(root, end_on_exit=False):
        logger.log_pre_api_call("gpt-4o", [], success_kwargs)
    asyncio.run(logger.async_log_success_event(success_kwargs, None, success_start, success_start + 0.5))
    success: Final = exporter.get_finished_spans()[-1]
    assert success.start_time == to_ns(success_start)
    assert success.status.status_code is not StatusCode.ERROR
    root.end()


def _logger_with_events(enable_events):
    from opentelemetry.sdk._logs.export import InMemoryLogExporter

    cfg = OpenTelemetryV2Config(exporter="in_memory", enable_events=enable_events)
    span_exporter = InMemorySpanExporter()
    tracer_provider = providers.build_tracer_provider(cfg, exporter=span_exporter)
    log_exporter = InMemoryLogExporter()
    logger_provider = providers.build_logger_provider(cfg, log_exporter=log_exporter)
    logger = OpenTelemetryV2(config=cfg, tracer_provider=tracer_provider, logger_provider=logger_provider)
    return logger, span_exporter, log_exporter


def test_enable_events_records_operation_exception_through_failure_callback():
    """With ``enable_events`` on, a real failure callback records the GenAI
    ``gen_ai.client.operation.exception`` log event, carrying the traceback from
    the standard logging payload and correlated to the LLM-call span."""
    from litellm.integrations.otel.model.semconv import ExceptionEvent, GenAIEvent

    logger, span_exporter, log_exporter = _logger_with_events(enable_events=True)
    payload = _payload(
        status="failure",
        error_information={
            "error_class": "RateLimitError",
            "error_message": "429 rate limited",
            "traceback": "Traceback (most recent call last) ...",
        },
    )
    _emit_llm(logger, _kwargs(payload=payload), fail=True)

    (span,) = span_exporter.get_finished_spans()
    (log,) = log_exporter.get_finished_logs()
    record = log.log_record
    assert record.attributes["event.name"] == GenAIEvent.OPERATION_EXCEPTION
    assert record.attributes[ExceptionEvent.TYPE] == "RateLimitError"
    assert record.attributes[ExceptionEvent.MESSAGE] == "429 rate limited"
    assert record.attributes[ExceptionEvent.STACKTRACE] == "Traceback (most recent call last) ..."
    assert record.trace_id == span.context.trace_id
    assert record.span_id == span.context.span_id


@pytest.mark.parametrize(
    ("callback_name", "disabled", "exported"),
    [
        pytest.param(None, ("s3", "otel"), False, id="otel"),
        pytest.param("langfuse_otel", ("opentelemetry",), False, id="opentelemetry-behind-a-preset"),
        pytest.param("langtrace", ("langtrace",), False, id="langtrace-exports-through-the-generic-exporter"),
        pytest.param("langfuse_otel", ("langfuse_otel",), True, id="a-preset-name-keeps-the-generic-signals"),
        pytest.param(None, ("langtrace",), True, id="another-callback"),
        pytest.param(None, (), True, id="nothing-disabled"),
    ],
)
def test_a_failed_call_reaches_the_generic_logs_and_metrics_unless_the_request_disabled_them(
    callback_name: str | None, disabled: tuple[str, ...], exported: bool
) -> None:
    from opentelemetry.sdk._logs.export import InMemoryLogExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    cfg: Final = OpenTelemetryV2Config(
        exporters=(
            ExporterSpec(kind="in_memory"),
            *((ExporterSpec(kind="in_memory", owner=callback_name),) if callback_name == "langfuse_otel" else ()),
        ),
        enable_events=True,
        enable_metrics=True,
    )
    logs: Final = InMemoryLogExporter()
    reader: Final = InMemoryMetricReader()
    logger: Final = OpenTelemetryV2(
        config=cfg,
        callback_name=callback_name,
        logger_provider=providers.build_logger_provider(cfg, log_exporter=logs),
        meter_provider=MeterProvider(metric_readers=[reader]),
    )
    payload: Final = _payload(
        status="failure", error_information={"error_class": "BadRequestError", "error_message": "bad prompt"}
    )
    start: Final = datetime(2026, 5, 26, 12, 0, 0)
    kwargs: Final = {**_kwargs(payload=payload), "model": "gpt-4o", "call_type": "acompletion"}
    token: Final = set_request_disabled_backends(frozenset(disabled))
    try:
        logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
        asyncio.run(logger.async_log_failure_event(kwargs, None, start, start + timedelta(seconds=1)))
    finally:
        reset_request_disabled_backends(token)

    assert (bool(logs.get_finished_logs()), reader.get_metrics_data() is not None) == (exported, exported)


def test_events_off_by_default_records_no_log_event_on_failure():
    """``enable_events`` defaults to off: even with a logs pipeline injected, a
    failure records only the span-side error surface, no log event."""
    logger, span_exporter, log_exporter = _logger_with_events(enable_events=False)
    payload = _payload(
        status="failure",
        error_information={"error_class": "RateLimitError", "error_message": "429"},
    )
    _emit_llm(logger, _kwargs(payload=payload), fail=True)

    assert len(span_exporter.get_finished_spans()) == 1
    assert log_exporter.get_finished_logs() == ()
    assert OpenTelemetryV2Config(exporter="in_memory").enable_events is False


def test_sync_log_event_is_noop():
    """V2 closes the span async-only; the sync callback runs out-of-context, so
    it no-ops (the span stays open on the carrier until the async callback)."""
    logger, exporter = _logger()
    kwargs = _kwargs()
    logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
    logger.log_success_event(kwargs, None, None, None)
    logger.log_failure_event(kwargs, None, None, None)
    assert exporter.get_finished_spans() == ()


def test_missing_standard_logging_object_is_noop():
    """No carrier (``pre_call`` never ran) → the callback emits nothing."""
    logger, exporter = _logger()
    asyncio.run(logger.async_log_success_event({"litellm_params": {}}, None, None, None))
    assert exporter.get_finished_spans() == ()


def test_no_span_when_pre_call_never_ran():
    """A request rejected before the upstream call — at the auth/budget gate, or
    blocked by a pre-call guardrail — never reaches ``pre_call``, so there is no
    carrier and the failure log produces no phantom CLIENT span. This replaces the
    old post-hoc heuristics: "did pre_call run?" is the only signal needed."""
    logger, exporter = _logger()
    payload = _payload(
        status="failure",
        error_information={"error_class": "ProxyException", "error_code": "401"},
    )
    # No log_pre_api_call: the call never started.
    asyncio.run(logger.async_log_failure_event(_kwargs(payload=payload), None, None, None))
    assert exporter.get_finished_spans() == ()  # no phantom LLM span


def test_cache_hit_without_pre_call_emits_zero_cost_span():
    """A response served from the litellm cache never hands off to a provider,
    so ``pre_call`` never runs and ``api_call_start_time`` is never stamped,
    but the completed call's payload still warrants a span, carrying the cache
    attributes rather than being dropped like a gate rejection."""
    logger, exporter = _logger()
    payload: Final = _payload(
        cache_hit=True,
        response_cost=0.0,
        saved_cache_cost=0.002,
        cost_breakdown={"input_cost": 0.0, "output_cost": 0.0, "total_cost": 0.0, "tool_usage_cost": 0.0},
    )
    asyncio.run(logger.async_log_success_event(_kwargs(payload=payload), None, None, None))
    (span,) = exporter.get_finished_spans()
    assert span.attributes[LiteLLM.CACHE_HIT] is True
    assert span.attributes[LiteLLM.SAVED_CACHE_COST] == 0.002
    assert {
        name: span.attributes[f"{LiteLLM.COST_PREFIX}{name}"] for name in ("total", "input", "output", "tool_usage")
    } == {"total": 0.0, "input": 0.0, "output": 0.0, "tool_usage": 0.0}
    assert "server.address" not in span.attributes


def test_cache_miss_span_reports_cache_hit_false():
    logger, exporter = _logger()
    _emit_llm(logger, _kwargs(payload=_payload(cache_hit=False, saved_cache_cost=0.0)))
    (span,) = exporter.get_finished_spans()
    assert span.attributes[LiteLLM.CACHE_HIT] is False
    assert LiteLLM.SAVED_CACHE_COST not in span.attributes


@pytest.mark.parametrize("used_client_oauth_token", (True, False))
def test_llm_span_reports_whether_the_client_oauth_token_was_used(used_client_oauth_token: bool) -> None:
    logger, exporter = _logger()
    _emit_llm(logger, _kwargs(payload=_payload(metadata={"used_client_oauth_token": used_client_oauth_token})))
    (span,) = exporter.get_finished_spans()
    assert span.attributes[LiteLLM.USED_CLIENT_OAUTH_TOKEN] is used_client_oauth_token


@pytest.mark.parametrize("metadata", ({}, {"used_client_oauth_token": None}), ids=("missing", "none"))
def test_llm_span_omits_the_client_oauth_token_attribute_when_unknown(metadata: dict[str, object]) -> None:
    logger, exporter = _logger()
    _emit_llm(logger, _kwargs(payload=_payload(metadata=metadata)))
    (span,) = exporter.get_finished_spans()
    assert LiteLLM.USED_CLIENT_OAUTH_TOKEN not in span.attributes


def test_cache_miss_without_pre_call_still_emits_no_span():
    """The cache-hit relaxation is not a general loosening: a success callback
    with no ``pre_call`` carrier and no cache hit still emits nothing."""
    logger, exporter = _logger()
    payload: Final = _payload(cache_hit=False, response_cost=0.002)
    asyncio.run(logger.async_log_success_event(_kwargs(payload=payload), None, None, None))
    assert exporter.get_finished_spans() == ()


def test_real_llm_failure_still_emitted():
    """A genuine LLM failure: ``pre_call`` ran (the call was attempted), so the
    CLIENT span is opened at the boundary and closed ERROR."""
    logger, exporter = _logger()
    payload = _payload(
        status="failure",
        error_information={"error_class": "RateLimitError", "error_code": "429"},
    )
    _emit_llm(logger, _kwargs(payload=payload), fail=True)
    (span,) = exporter.get_finished_spans()
    assert span.name == "chat gpt-4o"
    assert span.status.status_code is StatusCode.ERROR


def test_provider_auth_failure_span_carries_stack_trace():
    """Regression for LIT-6163: a 401 the provider returned is not an expected
    client error, so the error span built from the real failure payload keeps
    ``litellm.provider.error.stack_trace`` alongside code and llm_provider."""
    from litellm.exceptions import AuthenticationError
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    try:
        raise AuthenticationError(
            message="AnthropicException - API key is invalid.", llm_provider="anthropic", model="claude-haiku-4-5"
        )
    except AuthenticationError as caught:
        error_information = StandardLoggingPayloadSetup.get_error_information(caught)
    logger, exporter = _logger()
    payload = _payload(status="failure", custom_llm_provider="anthropic", error_information=error_information)
    _emit_llm(logger, _kwargs(payload=payload), fail=True)
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "AuthenticationError"
    assert span.attributes["litellm.provider.error.code"] == "401"
    assert span.attributes["litellm.provider.error.llm_provider"] == "anthropic"
    assert "test_otel_v2_logger" in span.attributes["litellm.provider.error.stack_trace"]


def test_unmapped_provider_auth_failure_span_carries_stack_trace():
    """Regression for LIT-6163 on /v1/messages: that route logs the provider's
    raw exception (no llm_provider), and its error span keeps the stack trace."""
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
    from litellm.llms.anthropic.common_utils import AnthropicError

    try:
        raise AnthropicError(status_code=401, message='{"type":"authentication_error","message":"API key is invalid."}')
    except AnthropicError as caught:
        error_information = StandardLoggingPayloadSetup.get_error_information(caught)
    logger, exporter = _logger()
    payload = _payload(status="failure", custom_llm_provider="anthropic", error_information=error_information)
    _emit_llm(logger, _kwargs(payload=payload), fail=True)
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "AnthropicError"
    assert span.attributes["litellm.provider.error.code"] == "401"
    assert "test_otel_v2_logger" in span.attributes["litellm.provider.error.stack_trace"]


def test_idempotent_on_repeat_callback():
    """The carrier is the dedup: once the async callback closes the span and
    clears the carrier, a second callback firing emits nothing."""
    logger, exporter = _logger()
    kwargs = _kwargs()
    logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    assert len(exporter.get_finished_spans()) == 1


def test_evicted_carrier_completed_call_emits_one_deferred_span():
    """Eviction over the concurrency budget drops only the boundary carrier, not
    the call. When an evicted call later closes as a real completed call
    (``upstream_started``, payload present) it still emits exactly one span
    through the deferred branch, and a second close for the same id dedups. Only
    an evicted call that never closes goes unexported."""
    logger, exporter = _logger()
    kwargs = {**_kwargs(), "api_call_start_time": datetime(2026, 5, 26, 12, 0, 0, tzinfo=timezone.utc)}
    logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
    assert "call_1" in logger._open_llm_calls

    # Evict exactly as ``_store_open_call`` does over budget: drop the oldest
    # carrier and release its routed provider.
    _, evicted = logger._open_llm_calls.popitem(last=False)
    logger._release_carrier(evicted)
    assert not logger._open_llm_calls
    assert exporter.get_finished_spans() == ()  # the evicted boundary span is never exported

    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    spans = exporter.get_finished_spans()
    assert len(spans) == 1, "the evicted call's real close re-emits one deferred span, not zero"
    assert spans[0].name == "chat gpt-4o"
    assert spans[0].attributes[LiteLLM.CALL_ID] == "call_1"

    # Success-then-failure on one logging object: the deferred branch dedups by id.
    asyncio.run(logger.async_log_failure_event(kwargs, None, None, None))
    assert len(exporter.get_finished_spans()) == 1, "second close for the same id must not duplicate"


# --------------------------------------------------------------------------- #
#  MCP tool-call spans
# --------------------------------------------------------------------------- #


def _mcp_payload(**overrides):
    payload = {
        "call_type": "call_mcp_tool",
        "status": "success",
        "litellm_call_id": "mcp_1",
        "response_cost": 0.01,
        "metadata": {
            "user_api_key_team_id": "t1",
            "mcp_tool_call_metadata": {
                "name": "get_weather",
                "arguments": {"city": "Paris"},
                "result": {"temp_c": 21},
                "mcp_server_name": "weather-mcp",
                "mcp_server_resource": "https://weather.example.com",
                "mcp_session_id": "sess-abc123",
            },
        },
        "hidden_params": {},
    }
    payload.update(overrides)
    return payload


def _logger_capturing():
    cfg = OpenTelemetryV2Config(
        exporter="in_memory",
        legacy_compat=False,
        capture_message_content=CaptureMessageContent.SPAN_ONLY,
    )
    exporter = InMemorySpanExporter()
    tracer_provider = providers.build_tracer_provider(cfg, exporter=exporter)
    return OpenTelemetryV2(config=cfg, tracer_provider=tracer_provider), exporter


def test_mcp_tool_call_emits_client_span():
    """A closed MCP tool call becomes a CLIENT span named ``tools/call {tool}``,
    carrying the MCP semconv method/operation and the vendor server name."""
    logger, exporter = _logger()
    kwargs = {"standard_logging_object": _mcp_payload()}
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    (span,) = exporter.get_finished_spans()
    assert span.name == "tools/call get_weather"
    assert span.kind is SpanKind.CLIENT
    assert span.attributes["mcp.method.name"] == "tools/call"
    assert span.attributes["mcp.session.id"] == "sess-abc123"
    assert span.attributes[GenAI.OPERATION_NAME] == "execute_tool"
    assert span.attributes["gen_ai.tool.name"] == "get_weather"
    assert span.attributes[LiteLLM.MCP_SERVER_NAME] == "weather-mcp"
    assert span.attributes[LiteLLM.CALL_ID] == "mcp_1"
    assert span.status.status_code is StatusCode.UNSET
    # Tool I/O is content: withheld while capture is off (the default).
    assert "gen_ai.tool.call.arguments" not in span.attributes
    assert "gen_ai.tool.call.result" not in span.attributes


def test_mcp_tool_call_stateless_omits_session_id():
    """A stateless MCP call carries no ``mcp-session-id``, so the span must omit
    ``mcp.session.id`` rather than stamping an empty or ``None`` value."""
    logger, exporter = _logger()
    payload = _mcp_payload()
    del payload["metadata"]["mcp_tool_call_metadata"]["mcp_session_id"]
    asyncio.run(logger.async_log_success_event({"standard_logging_object": payload}, None, None, None))
    (span,) = exporter.get_finished_spans()
    assert "mcp.session.id" not in span.attributes
    assert span.attributes["mcp.method.name"] == "tools/call"


def test_mcp_tool_call_is_not_logged_as_llm_call():
    """The MCP branch must short-circuit the LLM-call path: even if ``pre_call``
    opened a stray carrier for this id, the result is one MCP span, never an LLM
    ``chat`` span."""
    logger, exporter = _logger()
    kwargs = {"standard_logging_object": _mcp_payload()}
    logger.log_pre_api_call(model="MCP: get_weather", messages=[], kwargs=kwargs)
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    (span,) = exporter.get_finished_spans()
    assert span.attributes["mcp.method.name"] == "tools/call"
    assert "gen_ai.request.model" not in span.attributes


def test_mcp_tool_call_captures_io_when_enabled():
    logger, exporter = _logger_capturing()
    kwargs = {"standard_logging_object": _mcp_payload()}
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    (span,) = exporter.get_finished_spans()
    assert '"Paris"' in span.attributes["gen_ai.tool.call.arguments"]
    assert "21" in span.attributes["gen_ai.tool.call.result"]


@pytest.mark.parametrize(
    ("capture_mode", "captures_content"),
    [
        (None, False),
        (CaptureMessageContent.NO_CONTENT, False),
        (CaptureMessageContent.SPAN_ONLY, True),
        (CaptureMessageContent.EVENT_ONLY, False),
        (CaptureMessageContent.SPAN_AND_EVENT, True),
    ],
)
def test_only_a_request_destination_can_turn_on_llm_payload_content(
    capture_mode: CaptureMessageContent | None, captures_content: bool
) -> None:
    config: Final = OpenTelemetryV2Config(
        exporter="in_memory",
        capture_message_content=CaptureMessageContent.NO_CONTENT,
    )
    exporter: Final = InMemorySpanExporter()
    logger: Final = OpenTelemetryV2(
        config=config, tracer_provider=providers.build_tracer_provider(config, exporter=exporter)
    )
    payload: Final = _payload(
        messages=[{"role": "user", "content": "prompt marker"}],
        response={
            "id": "resp_1",
            "model": "gpt-4o-2024",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "answer marker"}}],
        },
    )
    kwargs: Final = {
        **_kwargs(payload),
        "standard_callback_dynamic_params": {"capture_message_content": "span_only"},
    }
    destination: Final = OtelDestination(
        endpoint="http://team.local/api/public/otel",
        headers=MappingProxyType({"Authorization": "Basic dA=="}),
        callback_name="langfuse_otel",
        capture_message_content=capture_mode,
    )

    def emit() -> None:
        set_request_destinations((destination,))
        _emit_llm(logger, kwargs)

    contextvars.copy_context().run(emit)

    (span,) = exporter.get_finished_spans()
    assert ("gen_ai.input.messages" in span.attributes) is captures_content
    assert ("gen_ai.output.messages" in span.attributes) is captures_content


def test_mcp_tool_call_failure_marks_error():
    logger, exporter = _logger()
    payload = _mcp_payload(
        status="failure",
        error_information={"error_class": "MCPError", "error_message": "upstream 500"},
    )
    asyncio.run(logger.async_log_failure_event({"standard_logging_object": payload}, None, None, None))
    (span,) = exporter.get_finished_spans()
    assert span.name == "tools/call get_weather"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "MCPError"
    assert span.attributes["rpc.system"] == "jsonrpc"
    assert span.attributes["server.address"] == "weather.example.com"


def test_mcp_tool_call_deduped_on_repeat():
    logger, exporter = _logger()
    kwargs = {"standard_logging_object": _mcp_payload()}
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    assert len(exporter.get_finished_spans()) == 1


def test_mcp_tool_call_metadata_read_from_nested_metadata_not_top_level():
    """``mcp_tool_call_metadata`` lives under ``StandardLoggingPayload.metadata``;
    a top-level copy (the pre-fix shape the reader used to look at) must be ignored
    so the reader can't silently regress to producing an empty ``tools/call`` span
    with no session id, tool name, or server name."""
    logger, exporter = _logger()
    payload = _mcp_payload()
    # Move the real metadata to the top level only, mirroring the old buggy read
    # location. ``call_type`` still classifies this as an MCP call, so the span is
    # emitted, but none of its fields are reachable from the wrong nesting level.
    payload["mcp_tool_call_metadata"] = payload["metadata"].pop("mcp_tool_call_metadata")
    asyncio.run(logger.async_log_success_event({"standard_logging_object": payload}, None, None, None))
    (span,) = exporter.get_finished_spans()
    assert span.name == "tools/call"
    assert "mcp.session.id" not in span.attributes
    assert "gen_ai.tool.name" not in span.attributes
    assert LiteLLM.MCP_SERVER_NAME not in span.attributes


def _mcp_list_payload(**overrides):
    payload = {
        "call_type": "list_mcp_tools",
        "status": "success",
        "litellm_call_id": "mcp_list_1",
        "metadata": {
            "user_api_key_team_id": "t1",
            "spend_logs_metadata": {"mcp_operation": "list_tools"},
        },
        "hidden_params": {},
    }
    payload.update(overrides)
    return payload


def test_mcp_list_tools_emits_client_span():
    """An MCP ``tools/list`` discovery call becomes a CLIENT span named ``tools/list``,
    carrying only the MCP method and the call id. Per the GenAI MCP semconv the list
    span omits ``gen_ai.operation.name`` and ``gen_ai.tool.name`` (tool-call-only) and
    ``mcp.session.id`` (the list path threads no session id), so a naive reuse of the
    tool-call mapper would wrongly stamp them, and the pre-fix code emitted no span at
    all for a ``list_mcp_tools`` payload."""
    logger, exporter = _logger()
    kwargs = {"standard_logging_object": _mcp_list_payload()}
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    (span,) = exporter.get_finished_spans()
    assert span.name == "tools/list"
    assert span.kind is SpanKind.CLIENT
    assert span.attributes["mcp.method.name"] == "tools/list"
    assert span.attributes[LiteLLM.CALL_ID] == "mcp_list_1"
    assert span.status.status_code is StatusCode.UNSET
    # Bug-killers: no span pre-fix (empty exporter -> the unpack above raises), and a
    # tool-call-shaped fix would leak execute_tool / tool name / session id here.
    assert GenAI.OPERATION_NAME not in span.attributes
    assert "gen_ai.tool.name" not in span.attributes
    assert "mcp.session.id" not in span.attributes


_MCP_SPAN_CASES = [
    (_mcp_payload, "tools/call get_weather"),
    (_mcp_list_payload, "tools/list"),
]


def test_mcp_tool_call_names_its_rpc_system_and_upstream():
    """A tool-call span names the RPC system, and always alongside the upstream it called.

    A CLIENT span holding none of the ``rpc.*``/``http.*``/``db.*``/``messaging.*``
    families is unclassifiable, so a backend deriving a span type from them has nothing
    to derive from: Elastic APM indexed these spans as ``span.type=unknown`` with no
    ``span.subtype`` at all, and its span-links API then rejected the whole trace with
    ``Missing required fields (span.subtype)``.

    The two assertions are one invariant, not two. Naming the RPC system makes a
    consumer treat the span as a downstream dependency and key that dependency off
    ``server.address``/``server.port``; emitting the first without the second names the
    dependency ``:0``, which is worse than leaving the span unclassified.
    """
    logger, exporter = _logger()
    asyncio.run(logger.async_log_success_event({"standard_logging_object": _mcp_payload()}, None, None, None))
    (span,) = exporter.get_finished_spans()
    assert span.attributes["rpc.system"] == "jsonrpc"
    assert span.attributes["server.address"] == "weather.example.com"
    assert span.attributes["server.port"] == 443


@pytest.mark.parametrize(
    "resource",
    [None, "mcp://weather.example.com", "ws://weather.example.com"],
    ids=["no-resource", "scheme-with-no-default-port", "ws-scheme"],
)
def test_mcp_tool_call_omits_rpc_system_without_a_complete_upstream(resource):
    """A tool call drops the RPC system unless the full destination resolved.

    ``mcp_server_resource`` is absent whenever the tool name resolves to no registered
    server, and it is ``None`` for a transport with no host to log at all (stdio). A
    host-bearing scheme outside the HTTP(S) default-port map resolves an address but no
    port, and the ``url`` field is not scheme-validated, so that state is reachable from
    config. Each case names the dependency ``:0`` or ``host:0`` if ``rpc.system`` ships
    on its own, so the pairing is enforced here rather than left to the extractors
    happening to agree.
    """
    logger, exporter = _logger()
    payload = _mcp_payload()
    if resource is None:
        del payload["metadata"]["mcp_tool_call_metadata"]["mcp_server_resource"]
    else:
        payload["metadata"]["mcp_tool_call_metadata"]["mcp_server_resource"] = resource
    asyncio.run(logger.async_log_success_event({"standard_logging_object": payload}, None, None, None))
    (span,) = exporter.get_finished_spans()
    assert "rpc.system" not in span.attributes
    assert "server.port" not in span.attributes
    assert span.attributes["mcp.method.name"] == "tools/call"


def test_mcp_list_tools_omits_rpc_system_without_an_upstream():
    """The discovery span carries no upstream identity, so it must not claim to be RPC.

    ``tools/list`` reaches the callbacks with no ``mcp_tool_call_metadata``, so there is
    no ``server.address`` to attach and a listing can span several upstreams anyway.
    Naming ``rpc.system`` here would buy a ``span.subtype`` at the cost of a bogus ``:0``
    dependency node in every consumer that aggregates on it.
    """
    logger, exporter = _logger()
    asyncio.run(logger.async_log_success_event({"standard_logging_object": _mcp_list_payload()}, None, None, None))
    (span,) = exporter.get_finished_spans()
    assert "rpc.system" not in span.attributes
    assert "server.address" not in span.attributes


@pytest.mark.parametrize("make_payload, span_name", _MCP_SPAN_CASES)
def test_mcp_span_nests_under_transport_without_propagated_context(make_payload, span_name):
    """Almost no MCP client implements SEP-414, so ``params._meta`` normally carries
    no trace context. Rooting the span there split one tool call into two traces
    joined only by a link, which is how it surfaced in APM: the ``POST`` transaction
    and the ``tools/call`` span shared no ``trace_id``. With no remote parent to
    honor the span nests under the transport span instead, and records no link since
    the transport is now the real parent."""
    logger, exporter = _logger()
    transport = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(transport)
    asyncio.run(logger.async_log_success_event({"standard_logging_object": make_payload()}, None, None, None))
    transport.end()
    span = next(s for s in exporter.get_finished_spans() if s.name == span_name)
    assert span.parent is not None
    assert span.parent.span_id == transport.get_span_context().span_id
    assert span.context.trace_id == transport.get_span_context().trace_id
    assert span.links == ()


@pytest.mark.parametrize("make_payload, span_name", _MCP_SPAN_CASES)
def test_mcp_span_nests_under_this_messages_transport_not_the_session_opener(make_payload, span_name):
    """A *stateful* streamable-HTTP session runs every message on the single task
    spawned by that session's ``initialize`` POST, so the ``_request_root_span``
    ContextVar the ASGI request task writes is frozen at ``initialize`` inside the
    handler and never sees the later ``tools/call`` POST. Nesting on that anchor
    would hang every tool call of the session off the first request's (already
    ended) span, rendering skewed at the session's start. The gateway resolves the
    current message's transport on the request task and publishes it, so the span
    parents to the POST that actually carried this message."""
    logger, exporter = _logger()
    session_opener = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    this_message = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)

    async def session_task():
        token = set_mcp_message_transport_span(this_message)
        try:
            await logger.async_log_success_event({"standard_logging_object": make_payload()}, None, None, None)
        finally:
            reset_mcp_message_transport_span(token)

    async def initialize_request():
        # The anchor the session task inherits is the one ``initialize`` left behind;
        # spawning here reproduces the SDK's session task, which outlives this request.
        set_request_root_span(session_opener)
        await asyncio.create_task(session_task())

    asyncio.run(initialize_request())
    session_opener.end()
    this_message.end()
    span = next(s for s in exporter.get_finished_spans() if s.name == span_name)
    assert span.parent is not None
    assert span.parent.span_id == this_message.get_span_context().span_id
    assert span.context.trace_id == this_message.get_span_context().trace_id
    assert span.parent.span_id != session_opener.get_span_context().span_id
    assert span.context.trace_id != session_opener.get_span_context().trace_id


@pytest.mark.parametrize("make_payload, span_name", _MCP_SPAN_CASES)
def test_mcp_span_roots_without_transport_or_propagated_context(make_payload, span_name):
    """With neither a remote parent nor a transport span there is nothing to nest
    under, so the span legitimately starts its own root trace with no links."""
    logger, exporter = _logger()
    asyncio.run(logger.async_log_success_event({"standard_logging_object": make_payload()}, None, None, None))
    span = next(s for s in exporter.get_finished_spans() if s.name == span_name)
    assert span.parent is None
    assert span.links == ()


@pytest.mark.parametrize("make_payload, span_name", _MCP_SPAN_CASES)
def test_mcp_span_links_propagated_meta_trace_context_and_nests_under_transport(make_payload, span_name):
    """When the client propagates W3C trace context in the request's
    ``params._meta`` (SEP-414), the MCP span still nests under the gateway's own
    transport span — one renderable trace — and records the client's context as a
    span *link*. Parenting to the remote context instead would root the span in a
    trace whose root span never reaches the gateway's tracing backend, leaving the
    span unreachable from the trace view."""
    logger, exporter = _logger()
    transport = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(transport)
    token = set_mcp_message_trace_carrier({"traceparent": "00-11111111111111111111111111111111-2222222222222222-01"})
    try:
        asyncio.run(logger.async_log_success_event({"standard_logging_object": make_payload()}, None, None, None))
    finally:
        reset_mcp_message_trace_carrier(token)
    transport.end()
    span = next(s for s in exporter.get_finished_spans() if s.name == span_name)
    assert span.parent is not None
    assert span.parent.span_id == transport.get_span_context().span_id
    assert span.context.trace_id == transport.get_span_context().trace_id
    assert [link.context.trace_id for link in span.links] == [0x11111111111111111111111111111111]
    assert [link.context.span_id for link in span.links] == [0x2222222222222222]


@pytest.mark.parametrize("make_payload, span_name", _MCP_SPAN_CASES)
def test_mcp_span_without_transport_roots_and_links_propagated_context(make_payload, span_name):
    """With no transport span at all there is nothing of the gateway's to anchor
    to, so the span starts its own root trace — and the client context stays a
    span link there too, so the event keeps one shape everywhere."""
    logger, exporter = _logger()
    token = set_mcp_message_trace_carrier({"traceparent": "00-11111111111111111111111111111111-2222222222222222-01"})
    try:
        asyncio.run(logger.async_log_success_event({"standard_logging_object": make_payload()}, None, None, None))
    finally:
        reset_mcp_message_trace_carrier(token)
    span = next(s for s in exporter.get_finished_spans() if s.name == span_name)
    assert span.parent is None
    assert span.context.trace_id != 0x11111111111111111111111111111111
    assert [link.context.span_id for link in span.links] == [0x2222222222222222]


def test_mcp_span_links_unsampled_client_traceparent():
    """A client traceparent with the sampled flag off ('-00') still yields a valid
    remote context, so the link is recorded; the span's own recording follows the
    transport's sampling decision, never the client's flag."""
    logger, exporter = _logger()
    transport = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(transport)
    token = set_mcp_message_trace_carrier({"traceparent": "00-11111111111111111111111111111111-2222222222222222-00"})
    try:
        asyncio.run(logger.async_log_success_event({"standard_logging_object": _mcp_list_payload()}, None, None, None))
    finally:
        reset_mcp_message_trace_carrier(token)
    transport.end()
    span = next(s for s in exporter.get_finished_spans() if s.name == "tools/list")
    assert span.parent is not None
    assert span.parent.span_id == transport.get_span_context().span_id
    assert [link.context.span_id for link in span.links] == [0x2222222222222222]


@pytest.mark.parametrize("make_payload, span_name", _MCP_SPAN_CASES)
def test_mcp_span_ignores_client_supplied_baggage(make_payload, span_name):
    """The MCP span must NOT honor W3C Baggage from the client's ``params._meta``.

    ``params._meta`` is caller-controlled and the baggage processor stamps
    allowlisted baggage keys onto every span, so extracting remote baggage would
    let a client spoof a span's identity (e.g. ``litellm.team.id``). The propagator
    extracts trace context only, so the spoofed keys never reach the span while the
    legitimate traceparent parenting still works."""
    logger, exporter = _logger()
    transport = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(transport)
    token = set_mcp_message_trace_carrier(
        {
            "traceparent": "00-11111111111111111111111111111111-2222222222222222-01",
            "baggage": "litellm.team.id=spoofed-team,litellm.metadata.user_api_key_user_id=attacker",
        }
    )
    try:
        asyncio.run(logger.async_log_success_event({"standard_logging_object": make_payload()}, None, None, None))
    finally:
        reset_mcp_message_trace_carrier(token)
    transport.end()
    span = next(s for s in exporter.get_finished_spans() if s.name == span_name)
    # Trace context still honored (as a link): proves the carrier was processed,
    # not dropped wholesale.
    assert [link.context.span_id for link in span.links] == [0x2222222222222222]
    assert span.parent is not None
    assert span.parent.span_id == transport.get_span_context().span_id
    # Identity is the authenticated payload's team, never the client's spoofed value.
    assert span.attributes[LiteLLM.TEAM_ID] == "t1"
    assert "litellm.metadata.user_api_key_user_id" not in span.attributes


@pytest.mark.parametrize("make_payload, span_name", _MCP_SPAN_CASES)
def test_mcp_span_carries_authenticated_identity(make_payload, span_name):
    """An MCP span is labeled with the authenticated request's identity (team/key),
    seeded from the parsed payload like the LLM-call span. Without this seeding the
    span — parented to an empty remote context — would carry no team/key attribute at
    all, so it couldn't be attributed or filtered by team in the traces backend."""
    logger, exporter = _logger()
    asyncio.run(logger.async_log_success_event({"standard_logging_object": make_payload()}, None, None, None))
    span = next(s for s in exporter.get_finished_spans() if s.name == span_name)
    assert span.attributes[LiteLLM.TEAM_ID] == "t1"


def test_mcp_span_malformed_traceparent_nests_under_transport():
    """A malformed traceparent in ``params._meta`` must not crash or parent to a
    bogus span: the propagator ignores it, leaving no remote parent, so the span
    falls back to nesting under the transport span rather than starting a
    disconnected root trace."""
    logger, exporter = _logger()
    transport = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(transport)
    token = set_mcp_message_trace_carrier({"traceparent": "not-a-valid-traceparent"})
    try:
        asyncio.run(logger.async_log_success_event({"standard_logging_object": _mcp_list_payload()}, None, None, None))
    finally:
        reset_mcp_message_trace_carrier(token)
    transport.end()
    span = next(s for s in exporter.get_finished_spans() if s.name == "tools/list")
    assert span.parent is not None
    assert span.parent.span_id == transport.get_span_context().span_id
    assert span.links == ()


def test_mcp_span_with_propagated_context_nests_under_this_messages_transport():
    """With client context propagated, the span must still anchor to the POST
    carrying this message, not the stale session anchor — otherwise the tool call
    is attributed to whichever request opened the session."""
    logger, exporter = _logger()
    session_opener = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    this_message = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(session_opener)
    trace_token = set_mcp_message_trace_carrier(
        {"traceparent": "00-11111111111111111111111111111111-2222222222222222-01"}
    )
    transport_token = set_mcp_message_transport_span(this_message)
    try:
        asyncio.run(logger.async_log_success_event({"standard_logging_object": _mcp_list_payload()}, None, None, None))
    finally:
        reset_mcp_message_transport_span(transport_token)
        reset_mcp_message_trace_carrier(trace_token)
    session_opener.end()
    this_message.end()
    span = next(s for s in exporter.get_finished_spans() if s.name == "tools/list")
    assert span.parent is not None
    assert span.parent.span_id == this_message.get_span_context().span_id
    assert span.context.trace_id == this_message.get_span_context().trace_id
    assert [link.context.span_id for link in span.links] == [0x2222222222222222]


def test_pre_call_idempotent_keeps_first_span():
    """A retried call may re-enter ``pre_call`` with the same call id; the first
    span (with the true start time) is kept, not replaced."""
    logger, _ = _logger()
    kwargs = _kwargs()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    with trace.use_span(server, end_on_exit=False):
        logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
        first = logger._open_llm_calls["call_1"]
        logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
        second = logger._open_llm_calls["call_1"]
    server.end()
    assert first is second  # not overwritten


# --------------------------------------------------------------------------- #
#  Parent resolution — ambient context at the boundary (no metadata threading)
# --------------------------------------------------------------------------- #


def test_llm_span_parents_to_ambient_server_span():
    """The span is opened at ``pre_call`` while the server span is the active
    context, so it nests under it natively (no ``litellm_parent_otel_span``)."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    _emit_llm(logger, ambient=server)
    server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    llm_span = by_name["chat gpt-4o"]
    assert llm_span.parent is not None
    assert llm_span.parent.span_id == server.get_span_context().span_id


def test_llm_span_is_root_without_ambient_server_span():
    """No server span at ``pre_call`` → creation is deferred and the span is a
    root of its own trace (the SDK / no-proxy path)."""
    logger, exporter = _logger()
    _emit_llm(logger)
    (span,) = exporter.get_finished_spans()
    assert span.parent is None  # standalone (no proxy server span) → root


# --------------------------------------------------------------------------- #
#  Explicit request-root-span anchor — request-level spans (LLM call, guardrail)
#  parent to the captured server span, NOT to whatever span is momentarily
#  active. Regression cover for the two ambient-only failure modes:
#    * auth: the LLM/guardrail span must not nest under the live ``auth`` span;
#    * pass-through: the span must not orphan when closed off the request task.
# --------------------------------------------------------------------------- #


def test_llm_span_anchors_to_root_even_inside_active_phase_span():
    """Bug 1: a synthetic error log can fire ``pre_call`` while the ``auth`` phase
    span is the *active* context. The LLM span must still parent to the request
    root (the server span), never to the auth span it happens to be nested in."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    kwargs = _kwargs()
    # ``auth`` phase span is the active span when pre_call + close run.
    with trace.use_span(server, end_on_exit=False):
        with logger.start_phase_span("auth /chat/completions"):
            logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
            asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    llm_span = by_name["chat gpt-4o"]
    auth_span = by_name["auth /chat/completions"]
    # Parented to the server root, NOT the auth span it was emitted inside.
    assert llm_span.parent.span_id == server.get_span_context().span_id
    assert llm_span.parent.span_id != auth_span.get_span_context().span_id


def test_phase_event_lands_on_root_span_even_inside_active_phase_span():
    """Request phase marks (body parsed, pre-call done, deployment selected) are
    events on the server span: they must land on the anchored root even while the
    ``auth`` phase span is active, and on the ambient server span before the root
    is anchored (the body is parsed before auth anchors it)."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    with trace.use_span(server, end_on_exit=False):
        logger.add_phase_event("litellm.request.body_parsed")
        set_request_root_span(server)
        with logger.start_phase_span("auth /chat/completions"):
            logger.add_phase_event("litellm.request.pre_call_completed")
            logger.add_phase_event("litellm.request.deployment_selected", {"litellm.deployment.attempt": 1})
    server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    root_events = by_name[LITELLM_PROXY_REQUEST_SPAN_NAME].events
    assert [e.name for e in root_events] == [
        "litellm.request.body_parsed",
        "litellm.request.pre_call_completed",
        "litellm.request.deployment_selected",
    ]
    assert dict(root_events[2].attributes or {}) == {"litellm.deployment.attempt": 1}
    assert by_name["auth /chat/completions"].events == ()


def test_routing_attributes_stay_on_the_active_phase_while_retry_events_stay_on_root() -> None:
    logger, exporter = _logger()
    root: Final = logger.tracer.start_span("request", kind=SpanKind.SERVER)
    set_request_root_span(root)
    with trace.use_span(root, end_on_exit=True):
        logger.set_phase_attributes({"litellm.routing.cause": "outside phase"})
        with logger.start_phase_span("route auto-router"):
            logger.set_phase_attributes({"litellm.routing.router_config_id": "definition-1"})
            with logger.tracer.start_as_current_span("classifier transport"):
                logger.set_phase_attributes({"litellm.routing.cause": "heuristic"})
                logger.add_phase_event("litellm.request.retry", {"error.type": "TimeoutError"})
        logger.set_phase_attributes({"litellm.routing.cause": "after phase"})
    by_name: Final = {span.name: span for span in exporter.get_finished_spans()}
    route: Final = by_name["route auto-router"]
    assert route.attributes["litellm.routing.router_config_id"] == "definition-1"
    assert route.attributes["litellm.routing.cause"] == "heuristic"
    assert route.parent.span_id == root.get_span_context().span_id
    assert route.events == ()
    assert "litellm.routing.cause" not in by_name["request"].attributes
    assert "litellm.routing.cause" not in by_name["classifier transport"].attributes
    assert by_name["request"].events[0].attributes["error.type"] == "TimeoutError"


def test_live_llm_span_anchors_to_root_with_no_active_span():
    """Bug 2 (pass-through), live path: even with no span active at ``pre_call``,
    the anchor is a recordable parent, so the span opens live under the server root
    instead of orphaning — and the detached close just ends it, in the right
    trace."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    kwargs = _kwargs()
    logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
    assert logger._open_llm_calls["call_1"].span is not None  # live, via anchor
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    llm_span = by_name["chat gpt-4o"]
    assert llm_span.parent.span_id == server.get_span_context().span_id
    assert llm_span.context.trace_id == server.get_span_context().trace_id


def test_deferred_llm_span_reads_anchor_at_close():
    """Bug 2, deferred path: when the anchor isn't visible at ``pre_call`` (a
    sync-only provider's thread-pool call) the span defers; the close — back on the
    request task, anchor visible — must parent it to the root, not orphan it."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    kwargs = _kwargs()
    # pre_call with NO anchor and no active span → deferred.
    logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
    assert logger._open_llm_calls["call_1"].span is None  # deferred
    # Anchor becomes visible at close (worker copied the request task's context).
    set_request_root_span(server)
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    llm_span = by_name["chat gpt-4o"]
    assert llm_span.parent.span_id == server.get_span_context().span_id
    assert llm_span.context.trace_id == server.get_span_context().trace_id


def test_synthetic_error_log_produces_no_llm_span():
    """Bug 1 root cause: a proxy-gate error log (auth/rate-limit) fires ``pre_call``
    for a request that never reached a provider. Tagged with
    ``LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL``, it must open no carrier and emit no
    LLM-call span — even though the failure callback also fires."""
    from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL

    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    payload = _payload(
        status="failure",
        error_information={"error_class": "ProxyException", "error_code": "401"},
    )
    kwargs = _kwargs(payload=payload)
    kwargs[LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL] = True
    with trace.use_span(server, end_on_exit=False):
        with logger.start_phase_span("auth /chat/completions"):
            logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
            assert "call_1" not in logger._open_llm_calls  # no carrier opened
            asyncio.run(logger.async_log_failure_event(kwargs, None, None, None))
    server.end()
    names = {s.name for s in exporter.get_finished_spans()}
    assert "chat gpt-4o" not in names  # no phantom LLM span
    assert "auth /chat/completions" in names  # auth span itself still recorded


def test_create_request_started_span_captures_anchor():
    """``create_litellm_proxy_request_started_span`` doubles as the anchor capture
    point: the active server span becomes the request root for later spans."""
    from litellm.integrations.otel.plumbing.context import request_root_span

    logger, _ = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    with trace.use_span(server, end_on_exit=False):
        returned = logger.create_litellm_proxy_request_started_span(start_time=datetime.now(), headers=None)
    server.end()
    assert returned.get_span_context().span_id == server.get_span_context().span_id
    assert request_root_span().get_span_context().span_id == server.get_span_context().span_id


def test_guardrail_span_anchors_to_root_inside_active_phase_span():
    """A guardrail emitted from a failure hook that runs inside the live ``auth``
    span must still be a sibling of the LLM call under the request root, not a
    child of auth."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    entry = {"guardrail_name": "my_guard", "guardrail_status": "success"}
    with trace.use_span(server, end_on_exit=False):
        with logger.start_phase_span("auth /chat/completions"):
            logger.emit_guardrail_span(entry)
    server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    guard = by_name["execute_guardrail my_guard"]
    auth_span = by_name["auth /chat/completions"]
    assert guard.parent.span_id == server.get_span_context().span_id
    assert guard.parent.span_id != auth_span.get_span_context().span_id


# --------------------------------------------------------------------------- #
#  LIT-4179 — proxy-level failures that never reach an LLM call must still stamp
#  the structured error.* attributes onto the request's spans, restoring the v1
#  behavior v2 dropped when it stopped subclassing ``OpenTelemetry``.
# --------------------------------------------------------------------------- #


def _proxy_exc(message, code):
    from litellm.proxy._types import ProxyException

    return ProxyException(message=message, type="bad_request_error", param=None, code=code)


def test_async_post_call_failure_hook_stamps_error_on_root_span():
    """PATH B: an endpoint-level failure (empty body rejected before dispatch)
    reaches ``async_post_call_failure_hook``; it must stamp error.* + an exception
    event on the anchored request root span."""
    from litellm.proxy._types import UserAPIKeyAuth

    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    exc = _proxy_exc("litellm.BadRequestError: messages is required", 400)
    result = asyncio.run(
        logger.async_post_call_failure_hook(request_data={}, original_exception=exc, user_api_key_dict=UserAPIKeyAuth())
    )
    server.end()
    assert result is None
    (span,) = exporter.get_finished_spans()
    assert span.attributes["error.type"] == "ProxyException"
    assert "messages is required" in span.attributes["error.message"]
    assert span.attributes["litellm.provider.error.code"] == "400"
    assert span.status.status_code is StatusCode.ERROR
    assert any(e.name == "exception" for e in span.events)


def test_async_post_call_failure_hook_falls_back_to_user_api_key_parent_span():
    """With no anchor set (a path that never captured the root), the hook must fall
    back to ``user_api_key_dict.parent_otel_span`` rather than dropping the error."""
    from litellm.proxy._types import UserAPIKeyAuth

    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    asyncio.run(
        logger.async_post_call_failure_hook(
            request_data={},
            original_exception=_proxy_exc("boom", 401),
            user_api_key_dict=UserAPIKeyAuth(parent_otel_span=server),
        )
    )
    server.end()
    (span,) = exporter.get_finished_spans()
    assert span.attributes["error.type"] == "ProxyException"
    assert span.attributes["litellm.provider.error.code"] == "401"


def test_async_post_call_failure_hook_stamps_the_mcp_messages_own_transport():
    """A failed MCP tool call is handled on the session's task, where the request
    root anchor is still the request that opened the session — an ended span, so the
    SDK dropped the write and the POST that actually failed carried no error at all.
    The hook must stamp the transport the gateway published for this message."""
    from litellm.proxy._types import UserAPIKeyAuth

    logger, exporter = _logger()
    session_opener = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    this_message = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)

    async def session_task():
        token = set_mcp_message_transport_span(this_message)
        try:
            await logger.async_post_call_failure_hook(
                request_data={},
                original_exception=_proxy_exc("Authorization failed for tool 'x'", 403),
                user_api_key_dict=UserAPIKeyAuth(),
            )
        finally:
            reset_mcp_message_transport_span(token)

    async def initialize_request():
        set_request_root_span(session_opener)
        await asyncio.create_task(session_task())

    asyncio.run(initialize_request())
    session_opener.end()
    this_message.end()
    by_id = {s.context.span_id: s for s in exporter.get_finished_spans()}
    failed = by_id[this_message.get_span_context().span_id]
    opener = by_id[session_opener.get_span_context().span_id]
    assert failed.attributes["error.type"] == "ProxyException"
    assert failed.status.status_code is StatusCode.ERROR
    assert "error.type" not in opener.attributes
    assert opener.status.status_code is not StatusCode.ERROR


def test_mcp_message_transport_reanchors_request_level_spans():
    """Publishing the message's transport also re-anchors the request root, so
    everything else the message emits lands on the request that carried it. Without
    that, a guardrail run during a tool call — like the identity attributes seeded
    onto the server span — attaches to the request that opened the session."""
    logger, exporter = _logger()
    session_opener = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    this_message = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)

    async def session_task():
        token = set_mcp_message_transport_span(this_message)
        try:
            logger.emit_guardrail_span({"guardrail_name": "my_guard", "guardrail_status": "success"})
        finally:
            reset_mcp_message_transport_span(token)

    async def initialize_request():
        set_request_root_span(session_opener)
        await asyncio.create_task(session_task())

    asyncio.run(initialize_request())
    session_opener.end()
    this_message.end()
    guard = next(s for s in exporter.get_finished_spans() if s.name == "execute_guardrail my_guard")
    assert guard.parent.span_id == this_message.get_span_context().span_id
    assert guard.parent.span_id != session_opener.get_span_context().span_id


def test_async_post_call_failure_hook_skips_a_transport_that_already_answered():
    """The published transport is only writable while its request is open. A
    notification POST answers before the session task is done with the message, and
    writing to the finished span is a no-op the SDK logs and discards, so the hook
    must fall through to the anchor instead of aiming at it."""
    from litellm.proxy._types import UserAPIKeyAuth

    logger, exporter = _logger()
    anchor = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    answered = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    answered.end()
    set_request_root_span(anchor)
    token = set_mcp_message_transport_span(answered)
    try:
        asyncio.run(
            logger.async_post_call_failure_hook(
                request_data={},
                original_exception=_proxy_exc("boom", 403),
                user_api_key_dict=UserAPIKeyAuth(),
            )
        )
    finally:
        reset_mcp_message_transport_span(token)
    anchor.end()
    by_id = {s.context.span_id: s for s in exporter.get_finished_spans()}
    assert by_id[anchor.get_span_context().span_id].attributes["error.type"] == "ProxyException"
    assert "error.type" not in by_id[answered.get_span_context().span_id].attributes


@pytest.mark.parametrize("passed_auth", (True, False))
def test_record_error_attributes_on_span_decorates_without_ending(passed_auth):
    """PATH A: a failure that dies before any LLM-call span (malformed body,
    validation) is stamped onto the instrumentor-owned SERVER span. The method must
    not end the span, and must pin error.code to the real response status (not the
    exception's own code).

    LIT-4780: the instrumentor never sees the exception (the proxy handler turns it
    into a JSONResponse), so nothing else marks the span as failed; the status and
    the exception event have to come from here or the trace shows the error message
    on an otherwise successful-looking request."""
    from litellm.proxy._types import UserAPIKeyAuth

    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    with capture_request_auth(RequestAuthSlot()):
        if passed_auth:
            set_request_auth(UserAPIKeyAuth())
        logger.record_error_attributes_on_span(server, _proxy_exc("Invalid JSON body", 400), 422)
    assert server.is_recording()
    server.end()
    (span,) = exporter.get_finished_spans()
    assert span.attributes["error.type"] == "ProxyException"
    assert span.attributes["error.message"] == "Invalid JSON body"
    assert span.attributes["litellm.provider.error.code"] == "422"
    assert span.status.status_code is StatusCode.ERROR
    assert [e.name for e in span.events] == ["exception"]


def test_record_error_attributes_on_span_does_not_duplicate_an_already_stamped_error():
    """A failure that already went through ``async_post_call_failure_hook`` reaches
    the exception handler too; the second stamp must keep one exception event while
    still repinning error.code to the real response status."""
    from litellm.proxy._types import UserAPIKeyAuth

    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    exc = _proxy_exc("Authentication Error, invalid key", 401)
    asyncio.run(
        logger.async_post_call_failure_hook(request_data={}, original_exception=exc, user_api_key_dict=UserAPIKeyAuth())
    )
    logger.record_error_attributes_on_span(server, exc, 400)
    server.end()
    (span,) = exporter.get_finished_spans()
    assert [e.name for e in span.events] == ["exception"]
    assert span.attributes["litellm.provider.error.code"] == "400"
    assert span.status.status_code is StatusCode.ERROR


class _ReplacesTheError(CustomLogger):
    def __init__(self, replacement: HTTPException | None) -> None:
        super().__init__()
        self.replacement: Final = replacement

    async def async_post_call_failure_hook(self, *_: object, **__: object) -> HTTPException | None:
        return self.replacement


async def _fail_provider_call(
    logger: OpenTelemetryV2,
    error: Exception,
    call_id: str,
    details: Mapping[str, object] = MappingProxyType({}),
    on_retry: bool = False,
) -> None:
    kwargs: Final = {
        "exception": error,
        "litellm_call_id": call_id,
        "current_attempt_api_call_start_time": datetime.now(timezone.utc),
        **details,
    }
    if on_retry:
        await logger.async_log_failed_attempt(kwargs, None, None)
        return
    await logger.async_log_failure_event(kwargs=kwargs, response_obj=None, start_time=None, end_time=None)


def _answered_server_span(
    original: Exception,
    *,
    passed_auth: bool = True,
    replacement: HTTPException | None = None,
    returned_by_route: bool = False,
    failed_provider_call: str | None = "the-request",
    route_type: str | None = None,
    call_details: Mapping[str, object] = MappingProxyType({}),
    on_retry: bool = False,
) -> tuple[ReadableSpan, ProxyException]:
    """The server span and client-facing error after ``original`` fails a request, through the proxy's real error path."""
    logger, exporter = _logger()
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    auth: Final = UserAPIKeyAuth()

    hooks: Final = ProxyLogging(user_api_key_cache=DualCache())
    data: Final = {"litellm_call_id": "the-request"}

    async def fail() -> ProxyException:
        try:
            raise original
        except Exception as error:
            if failed_provider_call is not None:
                await _fail_provider_call(logger, error, failed_provider_call, call_details, on_retry)
            if returned_by_route:
                await hooks.post_call_failure_hook(user_api_key_dict=auth, original_exception=error, request_data=data)
                unraised: Final = ProxyException(message=str(error), type="error", param=None, code=529)
                logger.record_error_attributes_on_span(server, unraised, 529)
                return unraised
            with pytest.raises(ProxyException) as raised:
                await ProxyBaseLLMRequestProcessing(data=data, route_type=route_type).handle_llm_api_exception(
                    e=error, user_api_key_dict=auth, proxy_logging_obj=hooks
                )
        logger.record_error_attributes_on_span(server, raised.value, int(raised.value.code))
        return raised.value

    with (
        patch.object(litellm, "callbacks", [logger, _ReplacesTheError(replacement)]),
        capture_request_auth(RequestAuthSlot()),
    ):
        if passed_auth:
            set_request_auth(auth)
        answered: Final = asyncio.run(fail())
    server.end()
    (span,) = exporter.get_finished_spans()
    assert span.attributes["litellm.provider.error.code"] == answered.code
    assert span.status.status_code is StatusCode.ERROR
    assert [e.attributes["exception.type"] for e in span.events] == [type(original).__name__]
    return span, answered


@pytest.mark.parametrize("returned_by_route", (True, False))
@pytest.mark.parametrize("llm_provider", ("openai", None))
@pytest.mark.parametrize("passed_auth", (True, False))
def test_server_span_keeps_the_provider_error_class_once_auth_passed(
    passed_auth: bool, llm_provider: str | None, returned_by_route: bool
) -> None:
    """LIT-12414: the exception handler sees the ``ProxyException`` built around the
    provider's error, and used to overwrite the class the failure hook had stamped."""
    span, answered = _answered_server_span(
        RateLimitError(message="slow down", llm_provider=llm_provider, model="gpt-5.4-nano"),
        passed_auth=passed_auth,
        returned_by_route=returned_by_route,
    )
    assert span.attributes["error.type"] == ("RateLimitError" if passed_auth else "ProxyException")
    assert span.attributes["error.message"] == answered.message


@pytest.mark.parametrize(
    "reply", ({"httpx_response": httpx.Response(429)}, {"httpx_response": httpx.Response(200), "stream": True})
)
def test_server_span_keeps_the_provider_error_class_when_the_reply_carried_the_error(reply: dict[str, object]) -> None:
    span, _ = _answered_server_span(
        RateLimitError(message="slow down", llm_provider="anthropic", model="claude-haiku-5-5"), call_details=reply
    )
    assert span.attributes["error.type"] == "RateLimitError"


def test_server_span_keeps_the_provider_error_class_of_a_failed_retry() -> None:
    span, _ = _answered_server_span(
        RateLimitError(message="slow down", llm_provider="openai", model="gpt-5.4-nano"), on_retry=True
    )
    assert span.attributes["error.type"] == "RateLimitError"


def test_server_span_keeps_the_provider_error_class_when_the_route_answers_an_overload_with_another_status() -> None:
    span, answered = _answered_server_span(_overloaded(), route_type="acompletion")
    assert answered.code == "503"
    assert span.attributes["error.type"] == "InternalServerError"


def test_server_span_the_hook_did_not_stamp_describes_the_error_the_handler_got() -> None:
    logger, exporter = _logger()
    hooked: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    unstamped: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(hooked)
    auth: Final = UserAPIKeyAuth()
    original: Final = BaseLLMException(status_code=429, message="slow down")
    answered: Final = ProxyException(message="slow down", type="error", param=None, code=429)
    answered.__cause__ = original
    with capture_request_auth(RequestAuthSlot()):
        set_request_auth(auth)
        asyncio.run(_fail_provider_call(logger, original, "the-request"))
        asyncio.run(
            logger.async_post_call_failure_hook(
                request_data={"litellm_call_id": "the-request"}, original_exception=original, user_api_key_dict=auth
            )
        )
        logger.record_error_attributes_on_span(unstamped, answered, 429)
    unstamped.end()
    (span,) = exporter.get_finished_spans()
    assert (span.attributes["error.type"], span.attributes["error.message"]) == ("ProxyException", "slow down")


@pytest.mark.parametrize(
    "original",
    (
        BaseLLMException(status_code=404, message="no such file"),
        openai.NotFoundError(
            "no such file", response=httpx.Response(404, request=httpx.Request("GET", "https://x")), body=None
        ),
    ),
)
def test_server_span_keeps_a_provider_error_litellm_did_not_map(original: Exception) -> None:
    span, _ = _answered_server_span(original)
    assert span.attributes["error.type"] == type(original).__name__


@pytest.mark.parametrize("returned_by_route", (True, False))
@pytest.mark.parametrize(
    "call_details",
    (
        pytest.param({"current_attempt_api_call_start_time": None}, id="refused-before-the-call"),
        pytest.param({LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL: True}, id="refused-by-the-proxy"),
        pytest.param({"_accounting_usage_observed": UsageObservation.KNOWN}, id="failed-after-the-answer-was-priced"),
        pytest.param({"httpx_response": httpx.Response(200)}, id="failed-after-the-provider-replied"),
    ),
)
def test_server_span_of_a_failure_that_is_not_the_providers_does_not_blame_the_provider(
    call_details: Mapping[str, object], returned_by_route: bool
) -> None:
    span, answered = _answered_server_span(
        RateLimitError(message="Model rate limit exceeded", llm_provider="openai", model="gpt-5.4-nano"),
        returned_by_route=returned_by_route,
        call_details=call_details,
    )
    assert span.attributes["error.type"] == "ProxyException"
    assert span.attributes["error.message"] == answered.message


def _overloaded() -> InternalServerError:
    return InternalServerError(
        message="Overloaded", llm_provider="anthropic", model="claude-haiku-5-5", provider_status_code=529
    )


def _judge_not_found() -> NotFoundError:
    return NotFoundError(message="no such judge", llm_provider="openai", model="judge")


@pytest.mark.parametrize("returned_by_route", (True, False))
@pytest.mark.parametrize("judge_error", (_judge_not_found, _overloaded))
def test_server_span_of_a_guardrails_own_failed_model_call_does_not_blame_the_requests_provider(
    judge_error: Callable[[], Exception], returned_by_route: bool
) -> None:
    span, answered = _answered_server_span(
        judge_error(),
        returned_by_route=returned_by_route,
        failed_provider_call="the-guardrails-judge",
        route_type="acompletion",
    )
    assert span.attributes["error.type"] == type(answered).__name__
    assert span.attributes["error.message"] == answered.message


def _provider(status: int) -> openai.AsyncOpenAI:
    message: Final = {"role": "assistant", "content": "hi"}
    reply: Final = {
        "id": "c",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    transport: Final = httpx.MockTransport(lambda _: httpx.Response(status, json=reply))
    return openai.AsyncOpenAI(api_key="x", http_client=httpx.AsyncClient(transport=transport), max_retries=0)


class _RejectsTheAnswer(CustomGuardrail):
    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: object
    ) -> None:
        raise _judge_not_found()


class _AsksAJudgeFirst(CustomGuardrail):
    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> None:
        if kwargs["litellm_call_id"] == "the-request":
            await litellm.acompletion(
                model="openai/judge",
                messages=[{"role": "user", "content": "ok?"}],
                client=_provider(200),
                litellm_call_id="the-judge",
            )


def _rejects_every_answer(_: str) -> bool:
    return False


def _server_span_after_a_routed_call_fails(
    provider_status: int, callbacks: Sequence[CustomGuardrail], rules: Sequence[Callable[[str], bool]] = ()
) -> tuple[ReadableSpan, ProxyException]:
    logger, exporter = _logger()
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    auth: Final = UserAPIKeyAuth()
    router: Final = litellm.Router(
        model_list=[{"model_name": "m", "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "x"}}],
        num_retries=0,
    )

    async def fail() -> ProxyException:
        try:
            await router.acompletion(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                client=_provider(provider_status),
                litellm_call_id="the-request",
            )
        except Exception as error:
            with pytest.raises(ProxyException) as raised:
                await ProxyBaseLLMRequestProcessing(data={"litellm_call_id": "the-request"}).handle_llm_api_exception(
                    e=error, user_api_key_dict=auth, proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache())
                )
            logger.record_error_attributes_on_span(server, raised.value, int(raised.value.code))
            return raised.value
        raise AssertionError("the call did not fail")

    with (
        patch.object(litellm, "callbacks", [logger, *callbacks]),
        patch.object(litellm, "post_call_rules", list(rules)),
        capture_request_auth(RequestAuthSlot()),
    ):
        set_request_auth(auth)
        answered: Final = asyncio.run(fail())
    server.end()
    (span,) = (s for s in exporter.get_finished_spans() if s.name == LITELLM_PROXY_REQUEST_SPAN_NAME)
    return span, answered


@pytest.mark.parametrize(
    ("callbacks", "rules"),
    (
        pytest.param((_RejectsTheAnswer(guardrail_name="judge"),), (), id="guardrail-on-the-deployment"),
        pytest.param((), (_rejects_every_answer,), id="post-call-rule"),
        pytest.param(
            (_AsksAJudgeFirst(guardrail_name="first"), _RejectsTheAnswer(guardrail_name="judge")), (), id="both-ends"
        ),
    ),
)
def test_server_span_of_an_answer_litellm_rejects_does_not_blame_the_provider(
    callbacks: Sequence[CustomGuardrail], rules: Sequence[Callable[[str], bool]]
) -> None:
    span, answered = _server_span_after_a_routed_call_fails(200, callbacks, rules)
    assert span.attributes["error.type"] == type(answered).__name__
    assert span.attributes["error.message"] == answered.message


def test_server_span_names_the_provider_error_after_a_guardrails_own_model_call_was_answered() -> None:
    span, _ = _server_span_after_a_routed_call_fails(429, (_AsksAJudgeFirst(guardrail_name="first"),))
    assert span.attributes["error.type"] == "RateLimitError"


@pytest.mark.parametrize(
    ("failed_call", "expected"), (("the-request", "NotFoundError"), ("the-judge", "ProxyException"))
)
def test_server_span_of_a_failure_reported_after_it_was_handled_names_only_the_requests_own_provider_error(
    failed_call: str, expected: str
) -> None:
    logger, exporter = _logger()
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    auth: Final = UserAPIKeyAuth()
    original: Final = _judge_not_found()
    answered: Final = ProxyException(message="no such judge", type="error", param=None, code=404)
    answered.__cause__ = original
    with capture_request_auth(RequestAuthSlot()):
        set_request_auth(auth)
        asyncio.run(_fail_provider_call(logger, original, failed_call))
        asyncio.run(
            logger.async_post_call_failure_hook(
                request_data={"litellm_call_id": "the-request"}, original_exception=original, user_api_key_dict=auth
            )
        )
        logger.record_error_attributes_on_span(server, answered, 404)
    server.end()
    (span,) = exporter.get_finished_spans()
    assert span.attributes["error.type"] == expected


def test_server_span_of_a_guardrail_that_wraps_its_own_failed_model_call_describes_the_error_the_handler_got() -> None:
    logger, exporter = _logger()
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    auth: Final = UserAPIKeyAuth()
    judge_error: Final = _judge_not_found()
    wrapped: Final = ProxyException(message="judge is down", type="error", param=None, code=500)
    wrapped.__cause__ = judge_error
    with capture_request_auth(RequestAuthSlot()):
        set_request_auth(auth)
        asyncio.run(_fail_provider_call(logger, judge_error, "the-judge"))
        asyncio.run(
            logger.async_post_call_failure_hook(
                request_data={"litellm_call_id": "the-request"},
                original_exception=wrapped,
                user_api_key_dict=auth,
                traceback_str="the hook's traceback",
            )
        )
        with pytest.raises(ProxyException) as answered:
            raise wrapped
        logger.record_error_attributes_on_span(server, answered.value, 500)
    server.end()
    (span,) = exporter.get_finished_spans()
    assert "the hook's traceback" not in span.attributes.values()


def _guardrail_block() -> HTTPException:
    return HTTPException(400, {"error": "Blocked by policy blocker", "guardrail_name": "blocker"})


def _own_rate_limit() -> HTTPException:
    return ProxyRateLimitError(
        detail={"error": "Key over its limit", "guardrail_name": "blocker"}, llm_provider="openai"
    )


@pytest.mark.parametrize(
    ("refusal", "failed_provider_call"),
    ((_guardrail_block, None), (_guardrail_block, "the-request"), (_own_rate_limit, None)),
)
def test_server_span_of_a_proxy_refusal_carries_the_message_and_fields_the_client_got(
    refusal: Callable[[], HTTPException], failed_provider_call: str | None
) -> None:
    span, answered = _answered_server_span(refusal(), failed_provider_call=failed_provider_call)
    assert span.attributes["error.type"] == "ProxyException"
    assert span.attributes["error.message"] == span.status.description == answered.message
    assert not answered.message.startswith(("400", "429", "litellm."))
    fields = json.loads(span.attributes["litellm.provider.error.provider_specific_fields"])
    assert fields["guardrail_name"] == "blocker"


def test_server_span_describes_the_error_a_failure_callback_put_in_place_of_the_providers() -> None:
    span, answered = _answered_server_span(
        RateLimitError(message="slow down", llm_provider="openai", model="gpt-5.4-nano"),
        replacement=HTTPException(400, "Request blocked by policy"),
    )
    assert (answered.code, answered.message) == ("400", "Request blocked by policy")
    assert span.attributes["error.type"] == "ProxyException"
    assert span.attributes["error.message"] == span.status.description == "Request blocked by policy"


def test_record_error_attributes_on_span_ignores_below_400_and_missing_span():
    logger, _ = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    logger.record_error_attributes_on_span(None, _proxy_exc("boom", 400), 400)  # no span → no-op
    logger.record_error_attributes_on_span(server, None, 400)  # no exception → no-op
    server.end()
    assert "error.type" not in (server.attributes or {})


def test_start_phase_span_stamps_error_attributes_on_failure():
    """An ``auth`` phase span that dies (expired key) must carry the structured
    error.* attributes, not only the exception event ``use_span`` records."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    exc = _proxy_exc("Authentication Error, ExpiredToken", 401)
    with trace.use_span(server, end_on_exit=False):
        with contextlib.suppress(Exception):
            with logger.start_phase_span("auth /chat/completions"):
                raise exc
    server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    auth = by_name["auth /chat/completions"]
    assert auth.attributes["error.type"] == "ProxyException"
    assert "ExpiredToken" in auth.attributes["error.message"]
    assert auth.attributes["litellm.provider.error.code"] == "401"
    assert auth.status.status_code is StatusCode.ERROR
    assert any(e.name == "exception" for e in auth.events)


def test_start_phase_span_success_carries_no_error():
    logger, exporter = _logger()
    with logger.start_phase_span("auth /chat/completions"):
        pass
    (span,) = exporter.get_finished_spans()
    assert "error.type" not in span.attributes
    assert span.status.status_code is not StatusCode.ERROR


def test_real_logging_pre_call_opens_span_end_to_end():
    """Regression guard: a real ``LiteLLMLoggingObj.pre_call`` must fire
    ``log_pre_api_call`` on the V2 logger (via ``litellm.input_callback``), so the
    boundary span is opened and then closed by the success callback. If the logger
    is not wired into ``input_callback``, no span is produced at all."""
    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging

    logger, exporter = _logger()
    # Register exactly this logger as the (only) input callback pre_call iterates.
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(litellm, "input_callback", [logger], raising=False)
    try:
        logging_obj = Logging(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="acompletion",
            start_time=datetime.now(),
            litellm_call_id="call_e2e",
            function_id="fn",
        )
        # The wrapper always runs this before pre_call — it's what seeds
        # ``litellm_params`` and ``litellm_call_id`` into ``model_call_details``
        # (the call id is how the close callback correlates back to this span).
        logging_obj.update_environment_variables(
            litellm_params={"metadata": {}},
            optional_params={},
            model="gpt-4o",
        )
        # pre_call fires log_pre_api_call → opens the boundary span on the obj.
        logging_obj.pre_call(input="hi", api_key="sk-test")
        # The success callback closes it, reading the typed payload.
        logging_obj.model_call_details["standard_logging_object"] = _payload(litellm_call_id="call_e2e")
        asyncio.run(logger.async_log_success_event(logging_obj.model_call_details, None, None, None))
    finally:
        monkeypatch.undo()
    (span,) = exporter.get_finished_spans()
    assert span.name == "chat gpt-4o"


def test_deferred_span_parents_to_ambient_at_close():
    """When ``pre_call`` runs off the request task (a sync-only provider driven
    through a thread pool, where contextvars don't follow), no ambient parent is
    visible there, so span creation is deferred. The async callback — whose worker
    context was copied from the request task and so still carries the server span —
    then creates it parented to that server span, not as an orphan root."""
    logger, exporter = _logger()
    kwargs = _kwargs()
    # pre_call with NO ambient span (the thread-pool case) → deferred.
    logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    # The close callback runs with the (worker-copied) server span ambient.
    with trace.use_span(server, end_on_exit=False):
        asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    llm_span = by_name["chat gpt-4o"]
    assert llm_span.parent.span_id == server.get_span_context().span_id


# Inbound ``traceparent`` propagation is now the FastAPI instrumentor's job
# (see proxy_server's startup mount + ``test_otel_v2_mount``), not the logger's.


# --------------------------------------------------------------------------- #
#  Baggage promotion (LLM call writes identity into baggage so child spans
#  inherit team/key/model attrs).
# --------------------------------------------------------------------------- #


def test_baggage_identity_promoted_onto_llm_call():
    """On the deferred (SDK / no-proxy) path the callback seeds identity Baggage
    from the payload so the span is still labeled with team/key. (On the proxy
    boundary path identity rides in from auth-seeded ambient Baggage instead.)"""
    logger, exporter = _logger()
    _emit_llm(logger)
    (span,) = exporter.get_finished_spans()
    assert span.attributes[LiteLLM.TEAM_ID] == "t1"
    assert span.attributes[LiteLLM.TEAM_ALIAS] == "team one"
    assert span.attributes[GenAI.REQUEST_MODEL] == "gpt-4o"


class _Auth:
    """Stub matching the ``UserAPIKeyAuth`` fields the logger reads."""

    team_id = "t1"
    team_alias = "team one"
    team_metadata = {"tier": "gold", "cost_center": "42"}
    api_key = "hash1"
    user_id = "u1"
    org_id = None
    key_alias = "k1"
    end_user_id = None


def test_provider_model_and_team_metadata_on_real_boundary_flow():
    """End-to-end on the proxy boundary path (the gap a pure-emitter test misses):

    - ``litellm.team.metadata`` (filtered to the allowlisted sub-keys) is known
      at auth, so it rides identity Baggage seeded there onto EVERY span
      (server + LLM call).
    - ``litellm.provider.model`` is only known once routing picks a deployment
      (in the payload at close), AFTER the auth seed and AFTER the boundary span
      starts — so it can't ride Baggage. It's stamped directly on the LLM-call
      span by the mapper, and is absent from the server span (which starts first).
    """
    import json

    logger, exporter = _logger(team_metadata_keys=["tier", "cost_center"])
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    payload = _payload(
        hidden_params={"litellm_model_name": "azure/my-deployment"},
        metadata={
            "user_api_key_team_id": "t1",
            "user_api_key_team_alias": "team one",
            "user_api_key_hash": "hash1",
            "user_api_key_team_metadata": {"tier": "gold", "cost_center": "42"},
        },
    )
    kwargs = _kwargs(payload=payload)
    with trace.use_span(server, end_on_exit=False):
        # auth boundary: seed identity (provider model unknown here)
        logger.seed_request_identity(_Auth(), model="gpt-4o")
        # pre_call boundary opens the LLM span; success closes it from the payload
        logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
        asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    server.end()

    spans = {s.name: s for s in exporter.get_finished_spans()}
    llm = spans["chat gpt-4o"]
    srv = spans[LITELLM_PROXY_REQUEST_SPAN_NAME]
    # provider model: on the LLM call span, NOT the server span
    assert llm.attributes[LiteLLM.PROVIDER_MODEL] == "azure/my-deployment"
    assert LiteLLM.PROVIDER_MODEL not in srv.attributes
    # team metadata: on every span, JSON-serialized
    expected = {"tier": "gold", "cost_center": "42"}
    assert json.loads(llm.attributes[LiteLLM.TEAM_METADATA]) == expected
    assert json.loads(srv.attributes[LiteLLM.TEAM_METADATA]) == expected


def test_pre_call_hook_seeds_baggage_onto_server_and_child_spans():
    """The pre-call hook seeds identity Baggage in the request context so the
    server span (stamped directly) AND later child spans (service here, via the
    Baggage processor) carry identity — not just the LLM-call span. Only the
    caller's ``requester_metadata`` is read from the request dict, so a proxy-owned
    sibling such as ``requester_ip_address`` is not stamped from here even though
    the default allowlist names it, and an unlisted caller key is not promoted."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    data = {
        "model": "gpt-4o",
        "metadata": {"requester_ip_address": "127.0.0.1", "requester_metadata": {"trace_id": "abc"}},
    }

    async def _flow():
        # pre-call seeds baggage + stamps the active server span
        await logger.async_pre_call_hook(_Auth(), None, data, "completion")
        # a later service call (same task) must inherit the identity
        await logger.async_service_success_hook(payload=_ServicePayload("redis", "set"), parent_otel_span=server)

    with trace.use_span(server, end_on_exit=False):
        asyncio.run(_flow())
    server.end()

    spans = {s.name: s for s in exporter.get_finished_spans()}
    redis = spans["redis set"]
    assert redis.attributes[LiteLLM.TEAM_ID] == "t1"
    assert redis.attributes[LiteLLM.KEY_HASH] == "hash1"
    assert redis.attributes[f"{LiteLLM.METADATA_PREFIX}user_api_key_user_id"] == "u1"
    srv = spans[LITELLM_PROXY_REQUEST_SPAN_NAME]
    assert srv.attributes[LiteLLM.TEAM_ID] == "t1"  # stamped directly on the server span
    assert srv.attributes[f"{LiteLLM.METADATA_PREFIX}user_api_key_user_id"] == "u1"
    assert not any(
        k in (f"{LiteLLM.METADATA_PREFIX}requester_ip_address", f"{LiteLLM.METADATA_PREFIX}trace_id")
        for s in (redis, srv)
        for k in s.attributes
    )


_KEY_IDENTITY_ATTRIBUTES: Final = frozenset(
    {
        LiteLLM.TEAM_ID,
        LiteLLM.TEAM_ALIAS,
        LiteLLM.TEAM_METADATA,
        LiteLLM.KEY_HASH,
        LiteLLM.END_USER,
        f"{LiteLLM.METADATA_PREFIX}team_id",
        f"{LiteLLM.METADATA_PREFIX}team_alias",
    }
)


def _key_identity_attributes(span: ReadableSpan) -> frozenset[str]:
    return frozenset(
        key
        for key in span.attributes
        if key in _KEY_IDENTITY_ATTRIBUTES or key.startswith(f"{LiteLLM.METADATA_PREFIX}user_api_key")
    )


@pytest.mark.parametrize("opened_at_provider_handoff", [True, False])
def test_redact_user_api_key_info_keeps_key_identity_off_every_span(
    monkeypatch: pytest.MonkeyPatch, opened_at_provider_handoff: bool
) -> None:
    import litellm

    class _EndUserAuth(_Auth):
        org_id = "o1"
        end_user_id = "eu1"

    monkeypatch.setattr(litellm, "redact_user_api_key_info", True)
    logger, exporter = _logger(
        config=OpenTelemetryV2Config(
            exporter="in_memory",
            baggage_promoted_keys=[
                LiteLLM.TEAM_ID,
                LiteLLM.TEAM_ALIAS,
                LiteLLM.TEAM_METADATA,
                LiteLLM.KEY_HASH,
                LiteLLM.END_USER,
                GenAI.REQUEST_MODEL,
            ],
            baggage_team_metadata_keys=["tier"],
            baggage_metadata_keys=[*DEFAULT_BAGGAGE_METADATA_KEYS, "team_id", "team_alias"],
        )
    )
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    kwargs: Final = {
        **_kwargs(
            payload=_payload(
                end_user="eu1",
                metadata={
                    "team_id": "t1",
                    "team_alias": "team one",
                    "user_api_key_team_id": "t1",
                    "user_api_key_team_alias": "team one",
                    "user_api_key_hash": "hash1",
                    "user_api_key_user_id": "u1",
                    "user_api_key_org_id": "o1",
                    "user_api_key_alias": "k1",
                    "user_api_key_end_user_id": "eu1",
                    "user_api_key_team_metadata": {"tier": "gold"},
                },
            )
        ),
        "api_call_start_time": datetime(2026, 5, 26, 12, 0, 0, tzinfo=timezone.utc),
    }

    async def _flow() -> None:
        await logger.async_pre_call_hook(_EndUserAuth(), None, {"model": "gpt-4o"}, "completion")
        if opened_at_provider_handoff:
            logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
        await logger.async_log_success_event(kwargs, None, None, None)
        await logger.async_service_success_hook(payload=_ServicePayload("redis", "set"), parent_otel_span=server)

    with trace.use_span(server, end_on_exit=False):
        asyncio.run(_flow())
    server.end()

    spans: Final = exporter.get_finished_spans()
    assert {span.name for span in spans} == {LITELLM_PROXY_REQUEST_SPAN_NAME, "chat gpt-4o", "redis set"}
    assert {span.name: _key_identity_attributes(span) for span in spans} == dict.fromkeys(
        (span.name for span in spans), frozenset()
    )
    assert all(span.attributes[GenAI.REQUEST_MODEL] == "gpt-4o" for span in spans)


@pytest.mark.parametrize("guardrails_only", [False, True])
def test_proxy_pre_call_hook_seeds_request_metadata_without_a_listed_otel_callback(monkeypatch, guardrails_only):
    """A V2 logger that is registered but not in ``litellm.callbacks`` (a team-only destination) still gets the
    caller's allowlisted ``requester_metadata`` from the proxy pre-call hook, keeps the model auth seeded, and a
    ``guardrails_only`` scan seeds nothing."""
    import litellm
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import ProxyLogging

    cfg: Final = OpenTelemetryV2Config(exporter="in_memory", baggage_metadata_keys=["requester_metadata.trace_id"])
    exporter: Final = InMemorySpanExporter()
    logger: Final = OpenTelemetryV2(config=cfg, tracer_provider=providers.build_tracer_provider(cfg, exporter=exporter))
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", logger)
    monkeypatch.setattr(litellm, "callbacks", [])
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    data: Final = {
        "model": "resolved-deployment",
        "metadata": {"requester_metadata": {"trace_id": "abc", "other": "x"}},
    }

    async def _flow():
        logger.seed_request_identity(_Auth(), model="client-alias")
        await ProxyLogging(user_api_key_cache=DualCache()).pre_call_hook(
            user_api_key_dict=_Auth(), data=data, call_type="completion", guardrails_only=guardrails_only
        )
        await logger.async_service_success_hook(payload=_ServicePayload("redis", "set"), parent_otel_span=server)

    with trace.use_span(server, end_on_exit=False):
        asyncio.run(_flow())
    server.end()

    spans: Final = {s.name: s for s in exporter.get_finished_spans()}
    seeded: Final = None if guardrails_only else "abc"
    observed: Final = {
        name: (
            spans[name].attributes.get(f"{LiteLLM.METADATA_PREFIX}trace_id"),
            spans[name].attributes.get("gen_ai.request.model"),
        )
        for name in (LITELLM_PROXY_REQUEST_SPAN_NAME, "redis set")
    }
    assert observed == {
        LITELLM_PROXY_REQUEST_SPAN_NAME: (seeded, "client-alias"),
        "redis set": (seeded, "client-alias"),
    }, observed
    assert not any(any(k.endswith("other") for k in s.attributes) for s in spans.values()), sorted(spans)


def test_pre_call_hook_promotes_nested_request_metadata_key():
    """``baggage_metadata_keys: [requester_metadata.trace_id]`` reads the caller's
    ``metadata.trace_id`` (snapshotted by the proxy under ``requester_metadata``)
    and stamps ``litellm.metadata.trace_id`` on the server, LLM-call and service
    spans of the request; unlisted siblings are not promoted."""
    cfg = OpenTelemetryV2Config(exporter="in_memory", baggage_metadata_keys=["requester_metadata.trace_id"])
    exporter = InMemorySpanExporter()
    logger = OpenTelemetryV2(config=cfg, tracer_provider=providers.build_tracer_provider(cfg, exporter=exporter))
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    data = {"model": "gpt-4o", "metadata": {"requester_metadata": {"trace_id": "abc", "nested": {"deep": "x"}}}}
    kwargs = _kwargs()

    async def _flow():
        await logger.async_pre_call_hook(_Auth(), None, data, "completion")
        logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
        await logger.async_log_success_event(kwargs, None, None, None)
        await logger.async_service_success_hook(payload=_ServicePayload("redis", "set"), parent_otel_span=server)

    with trace.use_span(server, end_on_exit=False):
        asyncio.run(_flow())
    server.end()

    spans = {s.name: s for s in exporter.get_finished_spans()}
    key = f"{LiteLLM.METADATA_PREFIX}trace_id"
    assert spans[LITELLM_PROXY_REQUEST_SPAN_NAME].attributes[key] == "abc"
    assert spans["chat gpt-4o"].attributes[key] == "abc"
    assert spans["redis set"].attributes[key] == "abc"
    assert data == {"model": "gpt-4o", "metadata": {"requester_metadata": {"trace_id": "abc", "nested": {"deep": "x"}}}}
    assert not any(
        k.startswith(f"{LiteLLM.METADATA_PREFIX}requester_metadata") or k.endswith("deep")
        for s in spans.values()
        for k in s.attributes
    )


# --------------------------------------------------------------------------- #
#  Service hooks (Phase 3)
# --------------------------------------------------------------------------- #


class _Service:
    """Stub matching ``ServiceTypes(str, Enum)``."""

    def __init__(self, value):
        self.value = value


class _ServicePayload:
    def __init__(self, service="redis", call_type="set", error=None, caller=None, target=None):
        self.service = _Service(service)
        self.call_type = call_type
        self.caller = caller
        self.target = target
        self.error = error


def _service_parent(logger):
    """Helper: a live PROXY_REQUEST span to parent service spans under."""
    return logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)


async def _redis_get_through_service_logger(logger):
    """Drive a real ``RedisCache.async_get_cache`` (client doubled at the edge) through the real
    ``ServiceLogging`` into ``logger``, the way the proxy's cache reads reach OTel."""
    from unittest.mock import AsyncMock, MagicMock

    import litellm
    from litellm._service_logger import ServiceLogging
    from litellm.caching.redis_cache import RedisCache

    async_client = MagicMock()
    async_client.get = AsyncMock(return_value=None)
    async_client.ping = AsyncMock(return_value=True)
    with (
        patch("litellm._redis.get_redis_client", return_value=MagicMock()),
        patch("litellm._redis.get_redis_connection_pool", return_value=MagicMock()),
        patch("litellm._redis.get_redis_async_client", return_value=async_client),
        patch.object(litellm, "service_callback", [logger]),
        patch.object(
            litellm,
            "in_memory_llm_clients_cache",
            MagicMock(get_cache=MagicMock(return_value=None)),
        ),
    ):
        cache = RedisCache(host="127.0.0.1", port=6379, service_logger_obj=ServiceLogging())
        await cache.async_get_cache("otel-naming-key")
        await asyncio.gather(*(t for t in asyncio.all_tasks() if t is not asyncio.current_task()))


def test_redis_service_span_is_named_by_operation_and_keeps_the_caller_chain_as_an_attribute():
    """``redis.get``, not ``redis async_get_cache <- caller <- caller``: the stack walk that
    used to be spliced into the span name rides on ``litellm.service.caller`` instead, and the
    method name on ``db.operation.name``, so one operation is one span name."""
    logger, exporter = _logger()
    asyncio.run(_redis_get_through_service_logger(logger))
    (span,) = [s for s in exporter.get_finished_spans() if s.name.startswith("redis")]
    assert span.name == "redis.get"
    assert span.attributes[LiteLLM.SERVICE_CALL_TYPE] == "async_get_cache"
    assert span.attributes["db.operation.name"] == "async_get_cache"
    assert span.attributes[LiteLLM.SERVICE_CALLER] == "_redis_get_through_service_logger"
    assert LiteLLM.SERVICE_TARGET not in span.attributes


def test_service_span_is_named_by_purpose_when_the_producer_declares_a_target():
    """``redis.get llm_response``, the ``{operation} {target}`` shape the OTel database
    conventions ask for, while the raw method name stays on the attributes dashboards
    filter on (``litellm.service.call_type``, ``db.operation.name`` and the V1 ``call_type``)."""
    logger, exporter = _logger()
    parent = _service_parent(logger)
    try:
        asyncio.run(
            logger.async_service_success_hook(
                payload=_ServicePayload(
                    "redis",
                    "async_get_cache",
                    caller="_retrieve_from_cache <- _async_get_cache",
                    target="llm_response",
                ),
                parent_otel_span=parent,
            )
        )
    finally:
        parent.end()
    (span,) = [s for s in exporter.get_finished_spans() if s.name.startswith("redis")]
    assert span.name == "redis.get llm_response"
    assert span.kind is SpanKind.CLIENT
    assert span.attributes[LiteLLM.SERVICE_CALL_TYPE] == "async_get_cache"
    assert span.attributes["db.operation.name"] == "async_get_cache"
    assert span.attributes["call_type"] == "async_get_cache"
    assert span.attributes[LiteLLM.SERVICE_TARGET] == "llm_response"
    assert span.attributes[LiteLLM.SERVICE_CALLER] == "_retrieve_from_cache <- _async_get_cache"


@pytest.mark.parametrize(
    ("call_type", "targeted", "untargeted"),
    [
        ("async_get_cache", "redis.get auth_objects", "redis.get"),
        ("async_batch_get_cache", "redis.mget auth_objects", "redis.mget"),
        ("async_set_cache_pipeline_with_ttls", "redis.set auth_objects", "redis.set"),
        ("async_increment_pipeline", "redis.incr auth_objects", "redis.incr"),
        ("async_increment_if_present", "redis.incr auth_objects", "redis.incr"),
        ("async_delete_cache", "redis.delete auth_objects", "redis.delete"),
        ("async_scan_iter", "redis.scan auth_objects", "redis.scan"),
        ("request_redis_batch", "redis.pipeline auth_objects", "redis.pipeline"),
        ("async_frobnicate", "redis async_frobnicate", "redis async_frobnicate"),
    ],
)
def test_service_span_verb_follows_the_cache_method_behind_the_call(call_type, targeted, untargeted):
    """Every known Redis method renders as ``redis.{verb}``, with the key family appended when
    the producer declared one, so one trace never mixes ``redis.get llm_response`` with
    ``redis async_get_cache``; an unknown method keeps the raw ``{service} {call_type}`` name."""
    from litellm.integrations.otel.model.payloads import ServiceSpanData
    from litellm.integrations.otel.model.spans import service_span_name

    assert (
        service_span_name(ServiceSpanData(service_name="redis", call_type=call_type, target="auth_objects")) == targeted
    )
    assert service_span_name(ServiceSpanData(service_name="redis", call_type=call_type)) == untargeted


@pytest.mark.parametrize(
    ("call_type", "event_metadata", "expected"),
    [
        ("get_data", {"table_name": "combined_view"}, "postgres.select LiteLLM_VerificationToken"),
        ("get_data", {"table_name": "team"}, "postgres.select LiteLLM_TeamTable"),
        ("get_data", {}, "postgres get_data"),
        ("get_generic_data", {"table_name": "users"}, "postgres.select LiteLLM_UserTable"),
        ("insert_data", {"table_name": "key"}, "postgres.insert LiteLLM_VerificationToken"),
        ("update_data", {"table_name": "team"}, "postgres.update LiteLLM_TeamTable"),
        ("delete_data", {"table_name": "user"}, "postgres.delete LiteLLM_UserTable"),
        ("get_user_object", {}, "postgres.select LiteLLM_UserTable"),
        ("get_key_object", {}, "postgres.select LiteLLM_VerificationToken"),
        ("_get_team_db_check", {}, "postgres.select LiteLLM_TeamTable"),
        ("get_org_object", {}, "postgres.select LiteLLM_OrganizationTable"),
        ("get_end_user_object", {}, "postgres.select LiteLLM_EndUserTable"),
        ("get_object_permission", {}, "postgres.select LiteLLM_ObjectPermissionTable"),
        ("commit_spend_updates", {"table_name": "LiteLLM_UserTable"}, "postgres.update LiteLLM_UserTable"),
        ("upsert_daily_spend", {"table_name": "LiteLLM_DailyTeamSpend"}, "postgres.upsert LiteLLM_DailyTeamSpend"),
        ("insert_spend_logs", {"table_name": "LiteLLM_SpendLogs"}, "postgres.insert LiteLLM_SpendLogs"),
        ("update_end_user_spend", {"table_name": "LiteLLM_EndUserTable"}, "postgres.upsert LiteLLM_EndUserTable"),
        ("migrate_config_credentials", {"table_name": "LiteLLM_Config"}, "postgres.update LiteLLM_Config"),
        ("migrate_sso_credentials", {"table_name": "LiteLLM_SSOConfig"}, "postgres.update LiteLLM_SSOConfig"),
        (
            "backfill_mcp_oauth_issuer",
            {"table_name": "LiteLLM_MCPServerTable"},
            "postgres.update LiteLLM_MCPServerTable",
        ),
        ("auto_register_jwt_mapping", {"table_name": "LiteLLM_JWTKeyMapping"}, "postgres.insert LiteLLM_JWTKeyMapping"),
        (
            "delete_orphaned_jwt_key",
            {"table_name": "LiteLLM_VerificationToken"},
            "postgres.delete LiteLLM_VerificationToken",
        ),
        ("save_email_settings", {"table_name": "LiteLLM_Config"}, "postgres.upsert LiteLLM_Config"),
        ("get_data", {"table_name": "DROP TABLE x"}, "postgres get_data"),
        ("get_data", {"table_name": "LiteLLM_NotInSchema"}, "postgres get_data"),
        ("some_new_helper", {"table_name": "key"}, "postgres some_new_helper"),
    ],
)
def test_postgres_service_span_is_named_by_sql_verb_and_prisma_table(call_type, event_metadata, expected):
    """A Postgres helper renders as ``postgres.{verb} {table}``: the verb comes from the helper,
    the table from the helper when it only ever touches one model and from the event's
    ``table_name`` metadata otherwise (only the bounded ``PrismaClient`` literals and
    ``LiteLLM_*`` model names resolve, so a stray string cannot become a span name). The
    ambient ``service_target`` names a cache key family and never leaks into the name."""
    from litellm.integrations.otel.model.payloads import ServiceSpanData
    from litellm.integrations.otel.model.spans import service_span_name

    data = ServiceSpanData(
        service_name="postgres", call_type=call_type, target="auth_objects", event_metadata=event_metadata
    )
    assert service_span_name(data) == expected


def test_service_target_declared_by_the_producer_rides_the_service_logger_payload():
    """``service_target`` is a contextvar the real ``ServiceLogging`` stamps onto the payload,
    so a producer names its key family once and every cache read inside picks it up."""
    logger, exporter = _logger()

    async def _lookup():
        with service_target("llm_response"):
            await _redis_get_through_service_logger(logger)

    asyncio.run(_lookup())
    (span,) = [s for s in exporter.get_finished_spans() if s.name.startswith("redis")]
    assert span.name == "redis.get llm_response"
    assert span.attributes[LiteLLM.SERVICE_TARGET] == "llm_response"
    assert span.attributes[LiteLLM.SERVICE_CALL_TYPE] == "async_get_cache"


def test_response_cache_lookup_nests_its_redis_read_under_a_cache_get_span_on_the_request_root():
    """The lookup runs inside a live ``cache.get llm_response`` phase span, a child of the
    server span, so the Redis GET is its child and sits before ``chat {model}`` in causal order
    instead of landing flat on the root."""
    logger, exporter = _logger()
    server = _service_parent(logger)

    async def _lookup():
        with logger.start_phase_span("cache.get llm_response"):
            await logger.async_service_success_hook(
                payload=_ServicePayload("redis", "async_get_cache", target="llm_response"),
                parent_otel_span=server,
            )

    try:
        with trace.use_span(server, end_on_exit=False):
            asyncio.run(_lookup())
    finally:
        server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    phase = by_name["cache.get llm_response"]
    redis = by_name["redis.get llm_response"]
    request_ctx = server.get_span_context()
    assert phase.kind is SpanKind.INTERNAL
    assert phase.parent.span_id == request_ctx.span_id
    assert not phase.links
    assert redis.parent.span_id == phase.context.span_id
    assert redis.context.trace_id == request_ctx.trace_id
    assert not redis.links


def test_response_cache_write_from_the_post_response_phase_is_one_linked_trace():
    """The write runs after the response is on the wire, so its ``cache.set llm_response``
    span detaches from the request as a linked root (the request trace keeps its real
    duration), and the Redis SET it issues nests under that root instead of detaching
    into a third, unrelated trace."""
    logger, exporter = _logger()
    server = _service_parent(logger)

    async def _write_task():
        with logger.start_phase_span("cache.set llm_response"):
            await logger.async_service_success_hook(
                payload=_ServicePayload("redis", "async_set_cache", target="llm_response"),
                parent_otel_span=server,
            )

    async def _request():
        with post_response_phase():
            task = asyncio.create_task(_write_task())
        await task

    try:
        with trace.use_span(server, end_on_exit=False):
            asyncio.run(_request())
    finally:
        server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    phase = by_name["cache.set llm_response"]
    redis = by_name["redis.set llm_response"]
    request_ctx = server.get_span_context()
    assert phase.parent is None
    assert phase.context.trace_id != request_ctx.trace_id
    assert [(link.context.trace_id, link.context.span_id) for link in phase.links] == [
        (request_ctx.trace_id, request_ctx.span_id)
    ]
    assert redis.parent.span_id == phase.context.span_id
    assert redis.context.trace_id == phase.context.trace_id
    assert not redis.links


def test_async_service_success_hook_emits_service_span():
    logger, exporter = _logger()
    parent = _service_parent(logger)
    try:
        asyncio.run(
            logger.async_service_success_hook(
                payload=_ServicePayload("redis", "set"),
                parent_otel_span=parent,
                event_metadata={"key1": "val1"},
            )
        )
    finally:
        parent.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    # Name disambiguates calls to the same service; redis is an outbound
    # datastore call, so it's a CLIENT span with db.* semconv.
    span = by_name["redis set"]
    assert span.kind is SpanKind.CLIENT
    assert span.attributes["db.system.name"] == "redis"
    assert span.attributes["db.operation.name"] == "set"
    assert span.attributes[LiteLLM.SERVICE_NAME] == "redis"
    assert span.attributes[LiteLLM.SERVICE_CALL_TYPE] == "set"
    # Canonical (V2) namespaced metadata key
    assert span.attributes[f"{LiteLLM.METADATA_PREFIX}key1"] == "val1"
    # V1 bare key (legacy dual-emit)
    assert span.attributes["key1"] == "val1"
    assert span.attributes["service"] == "redis"  # V1 bare key
    assert span.attributes["call_type"] == "set"  # V1 bare key
    # Success leaves status UNSET (semconv default), not forced OK.
    assert span.status.status_code is StatusCode.UNSET


def test_postgres_db_span_names_the_database_server_not_the_prisma_engine():
    """Prisma reaches Postgres over loopback, so without server.address the
    backend attributes the wait to localhost. The span is named by SQL verb and
    table, with the raw helper name kept on ``litellm.service.call_type`` for the
    metric labels and the verb, table and summary on the ``db.*`` semconv keys."""
    dsn = "postgresql://llmproxy:dbpassword9090@litellm-prod.abc123.us-east-1.rds.amazonaws.com:6432/litellm?schema=reporting"
    logger, exporter = _logger()
    parent = _service_parent(logger)
    try:
        with patch.dict(os.environ, {"DATABASE_URL": dsn}, clear=False):
            os.environ.pop("DATABASE_URL_READ_REPLICA", None)
            asyncio.run(
                logger.async_service_success_hook(
                    payload=_ServicePayload("postgres", "get_data"),
                    parent_otel_span=parent,
                    event_metadata={"table_name": "combined_view"},
                )
            )
    finally:
        parent.end()
    span = {s.name: s for s in exporter.get_finished_spans()}["postgres.select LiteLLM_VerificationToken"]
    assert span.kind is SpanKind.CLIENT
    assert span.parent.span_id == parent.get_span_context().span_id
    assert span.attributes[LiteLLM.SERVICE_CALL_TYPE] == "get_data"
    assert span.attributes["db.system.name"] == "postgresql"
    assert span.attributes["db.operation.name"] == "select"
    assert span.attributes["db.collection.name"] == "LiteLLM_VerificationToken"
    assert span.attributes["db.query.summary"] == "SELECT LiteLLM_VerificationToken"
    assert span.attributes["server.address"] == "litellm-prod.abc123.us-east-1.rds.amazonaws.com"
    assert span.attributes["server.port"] == 6432
    assert span.attributes["db.namespace"] == "litellm|reporting"
    assert span.attributes["db.system"] == "postgresql"
    exported = " ".join(str(value) for value in span.attributes.values())
    assert "dbpassword9090" not in exported
    assert "llmproxy" not in exported


def test_postgres_helper_without_a_known_table_keeps_the_legacy_name_and_the_verb_attribute():
    """A ``get_data`` event with no resolvable ``table_name`` must not ship as a half-named
    ``postgres.select``: it keeps the legacy ``postgres get_data`` name so the gap is visible,
    while ``db.operation.name`` still says SELECT and no ``db.collection.name`` is made up."""
    logger, exporter = _logger()
    parent = _service_parent(logger)
    try:
        asyncio.run(
            logger.async_service_success_hook(payload=_ServicePayload("postgres", "get_data"), parent_otel_span=parent)
        )
    finally:
        parent.end()
    span = {s.name: s for s in exporter.get_finished_spans()}["postgres get_data"]
    assert span.attributes["db.operation.name"] == "select"
    assert "db.collection.name" not in span.attributes
    assert "db.query.summary" not in span.attributes


def test_redis_service_span_attributes_keep_the_raw_method_on_db_operation_name():
    """The Postgres verb table must not reach Redis: a Redis call keeps its raw method on
    ``db.operation.name`` and never grows a ``db.collection.name``."""
    logger, exporter = _logger()
    parent = _service_parent(logger)
    try:
        asyncio.run(
            logger.async_service_success_hook(
                payload=_ServicePayload("redis", "async_get_cache", target="llm_response"),
                parent_otel_span=parent,
                event_metadata={"table_name": "key"},
            )
        )
    finally:
        parent.end()
    span = {s.name: s for s in exporter.get_finished_spans()}["redis.get llm_response"]
    assert span.attributes["db.operation.name"] == "async_get_cache"
    assert "db.collection.name" not in span.attributes


def test_async_service_failure_hook_marks_error_status():
    logger, exporter = _logger()
    parent = _service_parent(logger)
    try:
        asyncio.run(
            logger.async_service_failure_hook(
                payload=_ServicePayload("postgres", "query", caller="query <- get_user_object"),
                error="boom",
                parent_otel_span=parent,
            )
        )
    finally:
        parent.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    span = by_name["postgres query"]
    assert span.kind is SpanKind.CLIENT
    assert span.attributes["db.system.name"] == "postgresql"
    assert span.status.status_code is StatusCode.ERROR
    # Without an explicit error_type from the payload, V2 stamps the fallback.
    assert span.attributes["error.type"] == "error"
    assert span.attributes[LiteLLM.SERVICE_NAME] == "postgres"
    assert span.attributes[LiteLLM.SERVICE_CALLER] == "query <- get_user_object"


def test_async_service_failure_hook_preserves_payload_error_over_override():
    """When the payload itself carries an error, that takes precedence over the override."""
    logger, exporter = _logger()
    parent = _service_parent(logger)
    try:
        asyncio.run(
            logger.async_service_failure_hook(
                payload=_ServicePayload("postgres", "query", error="db-down"),
                error="override-only-used-when-payload-clean",
                parent_otel_span=parent,
            )
        )
    finally:
        parent.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    span = by_name["postgres query"]
    assert span.status.status_code is StatusCode.ERROR
    assert "db-down" in (span.status.description or "")


def test_metrics_only_ping_without_timing_or_parent_is_noop():
    """A success with no timing and no parent is a prometheus-only ping (the
    per-request ``self`` latency hook, in-memory queue gauges) — not a traceable
    operation, so no span is emitted."""
    logger, exporter = _logger()
    asyncio.run(logger.async_service_success_hook(payload=_ServicePayload(), parent_otel_span=None))
    assert exporter.get_finished_spans() == ()


def test_background_service_call_with_timing_emits_root_span(monkeypatch):
    """A background datastore call (no request → no parent) but with real timing
    still emits — as its own root trace — instead of being dropped."""
    monkeypatch.delenv("LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS", raising=False)
    logger, exporter = _logger()
    asyncio.run(
        logger.async_service_success_hook(
            payload=_ServicePayload("postgres", "query"),
            parent_otel_span=None,
            start_time=1.0,
            end_time=2.0,
        )
    )
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["postgres query"]
    # No parent → it's a root span of its own trace.
    assert spans[0].parent is None
    assert spans[0].kind is SpanKind.CLIENT


@pytest.fixture
def set_background_job_tracing(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[bool], None]]:
    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    def set_enabled(enabled: bool) -> None:
        monkeypatch.setenv("LITELLM_OTEL_V2", str(enabled))
        is_otel_v2_enabled.cache_clear()

    yield set_enabled
    is_otel_v2_enabled.cache_clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("v2_enabled", "config_value", "db_override", "tracing"),
    [
        (True, True, None, "grouped"),
        (True, False, True, "grouped"),
        (True, False, None, "off"),
        (True, True, False, "off"),
        (False, True, None, "unchanged"),
    ],
)
async def test_each_background_job_run_groups_service_spans_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    set_background_job_tracing: Callable[[bool], None],
    v2_enabled: bool,
    config_value: bool,
    db_override: bool | None,
    tracing: Literal["grouped", "off", "unchanged"],
) -> None:
    from litellm.integrations.otel.runtime import background_job_span, traced_background_job
    from litellm.proxy import proxy_server

    set_background_job_tracing(v2_enabled)
    logger, exporter = _logger(
        config=OpenTelemetryV2Config(exporter="in_memory", emit_background_service_spans=config_value)
    )
    logger.background_service_spans_db_override = db_override
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", logger)

    async def flush(*, operation: str) -> str:
        with background_job_span("nested_flush"):
            for service in ("postgres", "redis"):
                await logger.async_service_success_hook(
                    payload=_ServicePayload(service, operation), start_time=1.0, end_time=2.0
                )
        return operation

    run = traced_background_job("spend_flush", flush)
    assert await run(operation="first") == "first"
    assert await run(operation="second") == "second"
    spans = exporter.get_finished_spans()
    roots = [span for span in spans if span.parent is None]
    if tracing == "grouped":
        assert [(span.name, span.kind, span.links) for span in roots] == [
            ("litellm.background.spend_flush", SpanKind.INTERNAL, ()),
            ("litellm.background.spend_flush", SpanKind.INTERNAL, ()),
        ]
        assert roots[0].context.trace_id != roots[1].context.trace_id
        assert len(spans) == 6
        for root, operation in zip(roots, ("first", "second"), strict=True):
            assert {span.name for span in spans if span.parent == root.context} == {
                f"postgres {operation}",
                f"redis {operation}",
            }
    elif tracing == "off":
        assert spans == ()
    else:
        assert len(spans) == len(roots) == 4
        assert {span.name for span in roots} == {"postgres first", "redis first", "postgres second", "redis second"}


@pytest.mark.asyncio
async def test_idle_spend_monitor_recovery_groups_the_baseline_transaction(
    monkeypatch: pytest.MonkeyPatch, set_background_job_tracing: Callable[[bool], None]
) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.db.baseline_accounting import flush_baseline_accounting
    from litellm.proxy.db.log_db_metrics import record_db_io

    set_background_job_tracing(True)
    logger, exporter = _logger()
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", logger)
    monkeypatch.setattr(litellm, "service_callback", [logger])

    async def claim(_statement: str) -> tuple[()]:
        record_db_io()
        return ()

    @contextlib.asynccontextmanager
    async def transaction(*, timeout: timedelta) -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(execute_raw=AsyncMock(), query_raw=claim)

    client = SimpleNamespace(
        db=SimpleNamespace(tx=transaction),
        baseline_accounting_lock=asyncio.Lock(),
        baseline_accounting_transactions=[],
        baseline_accounting_recovery_due_at=float("-inf"),
    )
    await flush_baseline_accounting(client)
    await asyncio.sleep(0)

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {
        "litellm.background.flush_baseline_accounting",
        "postgres.transaction LiteLLM_AutoRouterBaselineComparison",
    }
    root = spans["litellm.background.flush_baseline_accounting"]
    assert root.parent is None
    assert spans["postgres.transaction LiteLLM_AutoRouterBaselineComparison"].parent == root.context


@pytest.mark.asyncio
async def test_background_response_sweep_groups_the_prune_and_lookup(
    monkeypatch: pytest.MonkeyPatch, set_background_job_tracing: Callable[[bool], None]
) -> None:
    from types import SimpleNamespace

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.db.db_span import db_span
    from litellm.proxy.db.log_db_metrics import record_db_io
    from litellm.proxy.pass_through_endpoints.background_response_polling import (
        BackgroundResponsePoller,
        sweep_background_response_polls,
    )

    set_background_job_tracing(True)
    logger, exporter = _logger()
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", logger)
    monkeypatch.setattr(litellm, "service_callback", [logger])

    async def prune(_created_before: datetime) -> None:
        async with db_span("delete_many", "LiteLLM_BackgroundResponseCreator"):
            record_db_io()

    async def unleased(_created_after: datetime, _now: datetime) -> tuple[()]:
        async with db_span("find_many", "LiteLLM_BackgroundResponseCreator"):
            record_db_io()
            return ()

    async def unused(*_args: object) -> NoReturn:
        pytest.fail("An empty sweep must not start polling")

    assert (
        await sweep_background_response_polls(
            SimpleNamespace(prune=prune, unleased=unleased),
            BackgroundResponsePoller(now=lambda: datetime(2025, 1, 1, tzinfo=timezone.utc)),
            unused,
            "https://api.example.com",
            unused,
            lambda creator: True,
        )
        == ()
    )
    await asyncio.sleep(0)

    spans = {span.name: span for span in exporter.get_finished_spans()}
    root = spans.pop("litellm.background.sweep_background_response_polls")
    assert root.parent is None
    assert {name: span.parent for name, span in spans.items()} == {
        "postgres.delete LiteLLM_BackgroundResponseCreator": root.context,
        "postgres.select LiteLLM_BackgroundResponseCreator": root.context,
    }


@pytest.mark.asyncio
async def test_background_job_scope_does_not_change_request_service_parenting(
    monkeypatch: pytest.MonkeyPatch, set_background_job_tracing: Callable[[bool], None]
) -> None:
    from litellm.integrations.otel.runtime import background_job_span
    from litellm.proxy import proxy_server

    set_background_job_tracing(True)
    logger, exporter = _logger()
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", logger)
    with logger.tracer_provider.get_tracer("test").start_as_current_span("request") as request:
        with background_job_span("redis_cache_flush"):
            await logger.async_service_success_hook(
                payload=_ServicePayload("redis", "write"), start_time=1.0, end_time=2.0
            )

    redis, request_span = exporter.get_finished_spans()
    assert redis.name == "redis write"
    assert redis.parent == request_span.context == request.get_span_context()


@pytest.mark.parametrize("config_source", ["env", "yaml"])
def test_disabled_background_service_spans_drop_parentless_successes_and_failures(monkeypatch, config_source):
    if config_source == "env":
        monkeypatch.setenv("LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS", "false")
        logger, exporter = _logger()
    else:
        logger, exporter = _logger(
            config=OpenTelemetryV2Config(exporter="in_memory", emit_background_service_spans=False)
        )

    payload = _ServicePayload("postgres", "query")
    asyncio.run(logger.async_service_success_hook(payload=payload, start_time=1.0, end_time=2.0))
    asyncio.run(logger.async_service_failure_hook(payload=payload, error="failed", start_time=1.0, end_time=2.0))

    assert exporter.get_finished_spans() == ()


@pytest.mark.asyncio
async def test_operator_filter_preserves_request_postgres_with_background_spans_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS", "false")
    monkeypatch.setenv("LITELLM_OTEL_EXCLUDED_SERVICES", "redis")
    monkeypatch.setenv("LITELLM_OTEL_EXCLUDED_SERVICES_SCOPE", "operator")
    exporter: Final = InMemorySpanExporter()
    monkeypatch.setitem(providers._EXPORTER_FACTORIES, "in_memory", lambda _spec: exporter)
    logger: Final = OpenTelemetryV2(config=OpenTelemetryV2Config(exporter="in_memory"))
    tracer: Final = logger.tracer_provider.get_tracer(__name__)
    postgres: Final = _ServicePayload("postgres", "query")
    try:
        await logger.async_service_success_hook(payload=postgres, start_time=1.0, end_time=2.0)
        with tracer.start_as_current_span("request"):
            await logger.async_service_success_hook(payload=_ServicePayload(), start_time=1.0, end_time=2.0)
            await logger.async_service_failure_hook(payload=postgres, error="failed", start_time=1.0, end_time=2.0)
        assert logger.tracer_provider.force_flush()
        failure, request = exporter.get_finished_spans()
        assert (failure.name, failure.parent, failure.status.status_code, request.name) == (
            "postgres query",
            request.context,
            StatusCode.ERROR,
            "request",
        )
    finally:
        logger.tracer_provider.shutdown()


def _logger_without_background_service_spans() -> tuple[OpenTelemetryV2, InMemorySpanExporter]:
    return _logger(config=OpenTelemetryV2Config(exporter="in_memory", emit_background_service_spans=False))


@pytest.mark.parametrize("parent_source", ["ambient", "threaded"])
@pytest.mark.parametrize("detached_by", ["post_response_phase", "ended_request"])
def test_disabled_background_service_spans_drop_service_calls_detached_from_their_request(
    parent_source: str, detached_by: str
) -> None:
    logger, exporter = _logger_without_background_service_spans()
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    payload: Final = _ServicePayload("redis", "async_set_cache")
    parent: Final = server if parent_source == "threaded" else None
    ambient: Final = server if parent_source == "ambient" else None
    if detached_by == "post_response_phase":
        try:
            _service_hook_from_post_response_task(
                logger, payload, parent=parent, ambient=ambient, end_time=_REQUEST_END
            )
        finally:
            server.end(end_time=to_ns(_REQUEST_END + 1))
    else:
        server.end(end_time=to_ns(_REQUEST_END))
        hook: Final = logger.async_service_success_hook(
            payload=payload, parent_otel_span=parent, start_time=_REQUEST_END + 0.1, end_time=_REQUEST_END + 0.5
        )
        with trace.use_span(ambient or INVALID_SPAN, end_on_exit=False):
            asyncio.run(hook)

    assert [s.name for s in exporter.get_finished_spans()] == [LITELLM_PROXY_REQUEST_SPAN_NAME]


@pytest.mark.parametrize("write_fails", [False, True])
def test_disabled_background_service_spans_drop_the_post_response_cache_write_but_keep_request_cache_reads(
    write_fails: bool,
) -> None:
    logger, exporter = _logger_without_background_service_spans()
    server: Final = _service_parent(logger)

    async def _write_task() -> None:
        payload: Final = _ServicePayload("redis", "async_set_cache", target="llm_response")
        with logger.start_phase_span("cache.set llm_response"):
            await (
                logger.async_service_failure_hook(payload=payload, error="redis down", parent_otel_span=server)
                if write_fails
                else logger.async_service_success_hook(payload=payload, parent_otel_span=server)
            )

    async def _request() -> None:
        with logger.start_phase_span("cache.get llm_response"):
            await logger.async_service_success_hook(
                payload=_ServicePayload("redis", "async_get_cache", target="llm_response"),
                parent_otel_span=server,
            )
        with post_response_phase():
            task: Final = asyncio.create_task(_write_task())
        await task

    try:
        with trace.use_span(server, end_on_exit=False):
            asyncio.run(_request())
    finally:
        server.end()
    spans: Final = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {LITELLM_PROXY_REQUEST_SPAN_NAME, "cache.get llm_response", "redis.get llm_response"}
    assert spans["cache.get llm_response"].parent.span_id == server.get_span_context().span_id
    assert spans["redis.get llm_response"].parent.span_id == spans["cache.get llm_response"].context.span_id


@pytest.mark.parametrize("opened_at_boundary", [True, False])
def test_disabled_background_service_spans_keep_model_calls_from_a_dropped_post_response_phase_in_the_request(
    opened_at_boundary: bool,
) -> None:
    logger, exporter = _logger_without_background_service_spans()
    root: Final = logger.tracer.start_span("POST /v1/chat/completions", kind=SpanKind.SERVER)
    set_request_root_span(root)
    classifier_kwargs: Final = {
        **_kwargs(_payload(model="gpt-4o-mini", litellm_call_id="call_classifier")),
        "api_call_start_time": datetime(2026, 5, 26, 12, 0, 0, tzinfo=timezone.utc),
    }
    classifier_kwargs["litellm_params"]["metadata"][INTERNAL_CALL_ORIGIN_METADATA_KEY] = (
        AUTOROUTER_CLASSIFIER_CALL_ORIGIN
    )

    with trace.use_span(root, end_on_exit=True), post_response_phase():
        with logger.start_phase_span("route auto-router"):
            if opened_at_boundary:
                _emit_llm(logger, classifier_kwargs)
            else:
                asyncio.run(logger.async_log_success_event(classifier_kwargs, None, None, None))
            redis_call: Final = logger.async_service_success_hook(
                payload=_ServicePayload("redis", "async_get_cache"), start_time=1.0, end_time=2.0
            )
            asyncio.run(redis_call)

    spans: Final = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"POST /v1/chat/completions", "chat gpt-4o-mini"}
    assert spans["chat gpt-4o-mini"].parent.span_id == root.get_span_context().span_id


@pytest.mark.parametrize("after_response", [False, True])
def test_disabled_background_service_spans_drop_phases_with_no_parent_and_their_service_calls(
    after_response: bool,
) -> None:
    logger, exporter = _logger_without_background_service_spans()

    async def _sdk_call() -> None:
        with post_response_phase() if after_response else contextlib.nullcontext():
            with logger.start_phase_span("cache.set llm_response" if after_response else "route chat-model"):
                await logger.async_service_success_hook(
                    payload=_ServicePayload("redis", "async_get_cache"), start_time=1.0, end_time=2.0
                )

    asyncio.run(_sdk_call())
    assert exporter.get_finished_spans() == ()


@pytest.mark.parametrize("emit_background_service_spans", [True, False])
def test_a_route_excluded_from_tracing_still_anchors_its_request_trace_id(emit_background_service_spans: bool) -> None:
    logger, exporter = _logger(
        config=OpenTelemetryV2Config(exporter="in_memory", emit_background_service_spans=emit_background_service_spans)
    )

    with request_trace_scope(True), logger.start_phase_span("auth /v1/chat/completions"):
        anchored: Final = logger.create_litellm_proxy_request_started_span(start_time=datetime.now(), headers=None)

    assert anchored is not None and anchored.get_span_context().is_valid
    assert exporter.get_finished_spans() == ()


@pytest.mark.parametrize("yaml_setting", [None, True])
def test_admin_background_service_span_toggle_updates_existing_logger_unless_yaml_configures_it(
    monkeypatch, yaml_setting
):
    from litellm.proxy import proxy_server

    env_var = "LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS"
    monkeypatch.setenv(env_var, "true")
    settings = {} if yaml_setting is None else {"emit_background_service_spans": yaml_setting}
    monkeypatch.setattr(proxy_server.litellm, "callback_settings", {"otel": settings})
    logger, exporter = _logger(config=OpenTelemetryV2Config(exporter="in_memory", **settings))
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", logger)
    proxy_server.ProxyConfig()._apply_db_environment_variables(
        {env_var: "false"}, revision=None, environment_before_db={}, read=1
    )

    asyncio.run(
        logger.async_service_success_hook(payload=_ServicePayload("postgres", "query"), start_time=1.0, end_time=2.0)
    )

    assert [span.name for span in exporter.get_finished_spans()] == ([] if yaml_setting is None else ["postgres query"])


@pytest.mark.parametrize(
    ("startup_env", "saved_value", "before", "after"),
    [
        (None, "false", [], ["postgres after"]),
        ("true", "false", [], ["postgres after"]),
        ("false", "true", ["postgres before"], []),
    ],
)
def test_removing_saved_background_service_span_setting_restores_env_or_default(
    monkeypatch, startup_env, saved_value, before, after
):
    from litellm.proxy import proxy_server

    env_var = "LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS"
    monkeypatch.delenv(env_var, raising=False)
    if startup_env is not None:
        monkeypatch.setenv(env_var, startup_env)
    environment_before_db = {} if startup_env is None else {env_var: startup_env}
    monkeypatch.setattr(proxy_server.litellm, "callback_settings", {"otel": {}})
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", None)
    proxy_config = proxy_server.ProxyConfig()
    proxy_config._apply_db_environment_variables({env_var: saved_value}, 1, environment_before_db, 1)
    logger, exporter = _logger()
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", logger)

    asyncio.run(
        logger.async_service_success_hook(payload=_ServicePayload("postgres", "before"), start_time=1.0, end_time=2.0)
    )
    assert [span.name for span in exporter.get_finished_spans()] == before
    proxy_config._apply_db_environment_variables({}, 2, environment_before_db, 2)
    asyncio.run(
        logger.async_service_success_hook(payload=_ServicePayload("postgres", "after"), start_time=3.0, end_time=4.0)
    )
    assert [span.name for span in exporter.get_finished_spans()] == before + after


@pytest.mark.parametrize(
    "yaml_keys", [(), ("emit_background_service_spans",), ("LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS",)]
)
def test_otel_callback_applies_yaml_background_span_setting_to_reused_preset(monkeypatch, yaml_keys):
    import litellm
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.litellm_core_utils import litellm_logging

    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS", "true")
    monkeypatch.setattr(litellm, "callback_settings", {"otel": dict.fromkeys(yaml_keys, False)})
    preset, exporter = _logger()
    preset.callback_name = "langfuse_otel"
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [preset])
    is_otel_v2_enabled.cache_clear()
    try:
        logger = litellm_logging.init_custom_logger_compatible_class_at_startup("otel", None, None)
        assert logger is preset
        asyncio.run(
            preset.async_service_success_hook(
                payload=_ServicePayload("postgres", "query"), start_time=1.0, end_time=2.0
            )
        )
    finally:
        is_otel_v2_enabled.cache_clear()

    assert [span.name for span in exporter.get_finished_spans()] == ([] if yaml_keys else ["postgres query"])


@pytest.mark.parametrize(
    ("yaml_settings", "expected"),
    [
        ({}, ("spend_logs_metadata.from_env",)),
        ({"server_span_metadata_keys": ["spend_logs_metadata.decision"]}, ("spend_logs_metadata.decision",)),
        ({"LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS": "spend_logs_metadata.decision"}, ("spend_logs_metadata.decision",)),
    ],
    ids=["yaml-unset", "yaml-list", "yaml-env-name"],
)
def test_otel_callback_applies_yaml_server_span_metadata_keys_to_reused_preset(monkeypatch, yaml_settings, expected):
    import litellm
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.litellm_core_utils import litellm_logging

    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS", "spend_logs_metadata.from_env")
    monkeypatch.setattr(litellm, "callback_settings", {"otel": yaml_settings})
    preset, _ = _logger()
    preset.callback_name = "langfuse_otel"
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [preset])
    is_otel_v2_enabled.cache_clear()
    try:
        logger = litellm_logging.init_custom_logger_compatible_class_at_startup("otel", None, None)
    finally:
        is_otel_v2_enabled.cache_clear()

    assert logger is preset
    assert preset.config.server_span_metadata_keys == expected


def test_internal_service_call_is_internal_kind_without_db_attrs():
    """A genuine internal service (background job) is an INTERNAL span, no db.*."""
    logger, exporter = _logger()
    asyncio.run(
        logger.async_service_success_hook(
            payload=_ServicePayload("reset_budget_job", "reset_budget"),
            parent_otel_span=None,
            start_time=1.0,
            end_time=2.0,
        )
    )
    span = exporter.get_finished_spans()[0]
    assert span.name == "reset_budget_job reset_budget"
    assert span.kind is SpanKind.INTERNAL
    assert "db.system.name" not in span.attributes
    assert span.attributes[LiteLLM.SERVICE_NAME] == "reset_budget_job"


def test_metrics_only_services_emit_no_span():
    """self / router / proxy_pre_call / auth duplicate gen-AI spans or get a live
    phase span — they are metrics-only and must not produce a service span."""
    for service in ("self", "router", "proxy_pre_call", "auth"):
        logger, exporter = _logger()
        asyncio.run(
            logger.async_service_success_hook(
                payload=_ServicePayload(service, "x"),
                parent_otel_span=None,
                start_time=1.0,
                end_time=2.0,
            )
        )
        assert exporter.get_finished_spans() == (), f"{service} should emit no span"


@pytest.mark.parametrize("emit_background", ["true", "false"])
def test_service_span_inherits_parent_when_provided(monkeypatch, emit_background):
    monkeypatch.setenv("LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS", emit_background)
    logger, exporter = _logger()
    parent = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    try:
        asyncio.run(logger.async_service_success_hook(payload=_ServicePayload(), parent_otel_span=parent))
    finally:
        parent.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    assert by_name["redis set"].parent.span_id == by_name[LITELLM_PROXY_REQUEST_SPAN_NAME].get_span_context().span_id


def test_service_span_prefers_ambient_context_over_threaded_parent():
    """Service/DB spans parent to the active (ambient) span when there is one, so
    they nest under whatever phase is active (e.g. a DB lookup under the live
    ``auth`` span). The threaded ``parent_otel_span`` is only a fallback for when
    ambient has no live span (a background service call)."""
    logger, exporter = _logger()
    ambient = logger._emitter.start_span(SpanRole.LLM_CALL, "chat gpt-4o")
    threaded = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    try:
        with trace.use_span(ambient, end_on_exit=False):
            asyncio.run(
                logger.async_service_success_hook(
                    payload=_ServicePayload("redis", "get"),
                    parent_otel_span=threaded,
                )
            )
    finally:
        ambient.end()
        threaded.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    assert by_name["redis get"].parent.span_id == ambient.get_span_context().span_id


_REQUEST_END = 1_000.0


def _ended_request_span(logger):
    """A PROXY_REQUEST span whose response already went out at ``_REQUEST_END``."""
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    server.end(end_time=to_ns(_REQUEST_END))
    return server


@pytest.mark.parametrize("parent_source", ["ambient", "threaded"])
def test_service_call_that_outlives_the_request_roots_its_own_trace_linked_to_the_request(parent_source):
    """Post-response work (spend tracking, the cache write, the spend-counter
    increment) finishes after the server span ended, so it did not add to the
    request's latency. Nesting it under the request would stretch the request
    trace past the response, so it starts its own trace and keeps the request
    reachable through a span link, whether the request span is the ambient
    context or the threaded ``parent_otel_span``."""
    logger, exporter = _logger()
    server = _ended_request_span(logger)
    hook = logger.async_service_success_hook(
        payload=_ServicePayload("postgres", "get_key_object"),
        parent_otel_span=server if parent_source == "threaded" else None,
        start_time=_REQUEST_END + 0.1,
        end_time=_REQUEST_END + 0.5,
    )
    if parent_source == "ambient":
        with trace.use_span(server, end_on_exit=False):
            asyncio.run(hook)
    else:
        asyncio.run(hook)
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    span = by_name["postgres.select LiteLLM_VerificationToken"]
    request_ctx = server.get_span_context()
    assert span.parent is None
    assert span.context.trace_id != request_ctx.trace_id
    assert [(link.context.trace_id, link.context.span_id) for link in span.links] == [
        (request_ctx.trace_id, request_ctx.span_id)
    ]


def test_service_call_that_finished_before_the_response_stays_in_the_request_trace():
    """The hook is dispatched with ``asyncio.create_task`` and can run after the
    response went out even though the call itself completed during the request.
    Its own end time decides: a call that ended before the request span did is
    request latency and stays a child of the request."""
    logger, exporter = _logger()
    server = _ended_request_span(logger)
    asyncio.run(
        logger.async_service_success_hook(
            payload=_ServicePayload("postgres", "get_user_object"),
            parent_otel_span=server,
            start_time=_REQUEST_END - 0.5,
            end_time=_REQUEST_END - 0.1,
        )
    )
    span = {s.name: s for s in exporter.get_finished_spans()}["postgres.select LiteLLM_UserTable"]
    assert span.parent.span_id == server.get_span_context().span_id
    assert span.context.trace_id == server.get_span_context().trace_id
    assert list(span.links) == []


def test_service_call_under_a_remote_parent_is_never_detached():
    """A propagated parent is a ``NonRecordingSpan`` with no end time of its own.
    Not recording is not the same as ended, so the call stays its child."""
    from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

    logger, exporter = _logger()
    remote = NonRecordingSpan(
        SpanContext(trace_id=0xABC, span_id=0x123, is_remote=True, trace_flags=TraceFlags(TraceFlags.SAMPLED))
    )
    asyncio.run(
        logger.async_service_success_hook(
            payload=_ServicePayload("redis", "get"),
            parent_otel_span=remote,
            start_time=_REQUEST_END + 0.1,
            end_time=_REQUEST_END + 0.5,
        )
    )
    span = {s.name: s for s in exporter.get_finished_spans()}["redis get"]
    assert span.parent.span_id == 0x123
    assert span.context.trace_id == 0xABC
    assert list(span.links) == []


def _service_hook_from_post_response_task(logger, payload, *, parent, ambient, end_time):
    """Log ``payload`` the way the proxy's post-response tail does: the hook runs on a
    task spawned from inside ``post_response_phase`` while the server span is still open."""

    async def _dispatch():
        with post_response_phase():
            task = asyncio.create_task(
                logger.async_service_success_hook(
                    payload=payload,
                    parent_otel_span=parent,
                    start_time=end_time - 0.4,
                    end_time=end_time,
                )
            )
        assert not in_post_response_phase(), "the phase must not leak into the request task"
        await task

    if ambient is None:
        asyncio.run(_dispatch())
        return
    with trace.use_span(ambient, end_on_exit=False):
        asyncio.run(_dispatch())


@pytest.mark.parametrize("parent_source", ["ambient", "threaded"])
def test_service_call_from_the_post_response_phase_detaches_before_the_server_span_ends(parent_source: str) -> None:
    """The streaming tail: the response-cache write and the success callbacks run
    after the client has the whole response but before the ASGI server span closes,
    so the call ends before its parent does. Timing alone would keep it a child;
    being dispatched from the post-response phase is what detaches it, with a link."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    assert server.is_recording()
    try:
        _service_hook_from_post_response_task(
            logger,
            _ServicePayload("redis", "async_set_cache"),
            parent=server if parent_source == "threaded" else None,
            ambient=server if parent_source == "ambient" else None,
            end_time=_REQUEST_END - 0.1,
        )
    finally:
        server.end(end_time=to_ns(_REQUEST_END))
    span = {s.name: s for s in exporter.get_finished_spans()}["redis.set"]
    request_ctx = server.get_span_context()
    assert span.end_time < server.end_time
    assert span.parent is None
    assert span.context.trace_id != request_ctx.trace_id
    assert [(link.context.trace_id, link.context.span_id) for link in span.links] == [
        (request_ctx.trace_id, request_ctx.span_id)
    ]


def test_service_call_from_the_post_response_phase_under_a_remote_parent_is_never_detached():
    from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

    logger, exporter = _logger()
    remote = NonRecordingSpan(
        SpanContext(
            trace_id=0xABC,
            span_id=0x123,
            is_remote=True,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
        )
    )
    _service_hook_from_post_response_task(
        logger,
        _ServicePayload("redis", "get"),
        parent=remote,
        ambient=None,
        end_time=_REQUEST_END,
    )
    span = {s.name: s for s in exporter.get_finished_spans()}["redis get"]
    assert span.parent.span_id == 0x123
    assert span.context.trace_id == 0xABC
    assert list(span.links) == []


def test_redis_write_from_a_success_callback_detaches_while_the_server_span_is_still_open():
    """The production dispatch path: ``Logging.async_success_handler`` runs the
    success callbacks, one of which writes to redis and logs the service span
    through the OTel logger. With the server span still recording (the streaming
    tail), the redis span must still root its own trace linked to the request."""
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.utils import ModelResponse

    logger, exporter = _logger()

    class _RedisWritingCallback(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            await logger.async_service_success_hook(
                payload=_ServicePayload(
                    "redis", "async_increment", caller="async_increment_cache <- async_log_success_event"
                ),
                parent_otel_span=None,
                start_time=_REQUEST_END - 0.5,
                end_time=_REQUEST_END - 0.1,
            )

    async def _request():
        logging_obj = Logging(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="acompletion",
            start_time=datetime.now(timezone.utc),
            litellm_call_id="call-1",
            function_id="fn-1",
            dynamic_async_success_callbacks=[_RedisWritingCallback()],
        )
        logging_obj.update_environment_variables(
            model="gpt-4o",
            user="u",
            optional_params={},
            litellm_params={"metadata": {}, "acompletion": True},
            custom_llm_provider="openai",
        )
        await logging_obj.async_success_handler(
            result=ModelResponse(model="gpt-4o", choices=[{"message": {"role": "assistant", "content": "ok"}}]),
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
        )

    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    try:
        with trace.use_span(server, end_on_exit=False):
            asyncio.run(_request())
    finally:
        server.end(end_time=to_ns(_REQUEST_END))
    span = {s.name: s for s in exporter.get_finished_spans()}["redis.incr"]
    request_ctx = server.get_span_context()
    assert span.end_time < server.end_time
    assert span.parent is None
    assert span.context.trace_id != request_ctx.trace_id
    assert [(link.context.trace_id, link.context.span_id) for link in span.links] == [
        (request_ctx.trace_id, request_ctx.span_id)
    ]
    assert span.attributes[LiteLLM.SERVICE_CALLER] == "async_increment_cache <- async_log_success_event"


# --------------------------------------------------------------------------- #
#  Proxy SERVER span lifecycle
# --------------------------------------------------------------------------- #


def test_create_proxy_request_started_span_returns_ambient_span():
    """V2 doesn't create a server span (the instrumentor does), but it returns
    the active server span so the proxy can thread it as the service-span parent
    — service logging only fires the OTel hook when that parent is non-None."""
    logger, exporter = _logger()
    # No ambient recordable span → None (and creates nothing).
    assert (
        logger.create_litellm_proxy_request_started_span(
            start_time=datetime.now(timezone.utc), headers={"traceparent": "x"}
        )
        is None
    )
    assert exporter.get_finished_spans() == ()
    # With an active server span, return it (do NOT create a new one).
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    with trace.use_span(server, end_on_exit=False):
        got = logger.create_litellm_proxy_request_started_span(start_time=datetime.now(timezone.utc), headers=None)
    server.end()
    assert got is server


# --------------------------------------------------------------------------- #
#  Constructor / proxy global guard
# --------------------------------------------------------------------------- #


def test_constructor_accepts_v1_compatible_kwargs():
    """Mirrors V1's positional shape — config / callback_name / providers / **kwargs."""
    cfg = OpenTelemetryV2Config(exporter="in_memory")
    tp = providers.build_tracer_provider(cfg)
    logger = OpenTelemetryV2(
        config=cfg,
        callback_name="otel",
        tracer_provider=tp,
        logger_provider=None,
        meter_provider=None,
        turn_off_message_logging=True,
    )
    assert logger.callback_name == "otel"
    assert logger.turn_off_message_logging is True
    assert logger.tracer is not None


def test_default_config_reads_env(monkeypatch):
    """No explicit config → reads env (exporter=console by default)."""
    monkeypatch.delenv("OTEL_EXPORTER", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_PROTOCOL", raising=False)
    logger = OpenTelemetryV2(
        tracer_provider=providers.build_tracer_provider(OpenTelemetryV2Config(exporter="in_memory"))
    )
    assert logger.config.exporter == "console"


def test_proxy_global_first_registered_wins(monkeypatch):
    """``_init_otel_logger_on_litellm_proxy`` claims the global only when empty."""
    proxy_server = pytest.importorskip("litellm.proxy.proxy_server")
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", None, raising=False)
    cfg = OpenTelemetryV2Config(exporter="in_memory")
    tp = providers.build_tracer_provider(cfg)

    first = OpenTelemetryV2(config=cfg, tracer_provider=tp)
    assert proxy_server.open_telemetry_logger is first

    second = OpenTelemetryV2(config=cfg, tracer_provider=tp)
    # Global still points at the first registration.
    assert proxy_server.open_telemetry_logger is first
    assert second is not first


def test_select_global_otel_v2_logger_reuses_existing_preset_logger():
    """The global-provider selection must reuse the logger the callback factory
    already built (e.g. an arize preset logger that folds the OTEL_* base exporter
    and its own exporter into one logger), not mint a second generic one.

    Regression for the orphan span: the startup publish used to search
    ``service_callback`` (which a preset logger does not always reach), miss the
    existing logger, and build a second generic ``OpenTelemetryV2`` whose provider
    became the OTel global. The server span then exported through that generic
    provider while the preset logger's gen-ai spans exported to the preset backend,
    so on that backend the LLM span had no parent. Selecting from the loggers the
    factory registered keeps one logger, one provider, one connected trace.
    """
    from litellm.integrations.otel.logger import select_global_otel_v2_logger

    cfg = OpenTelemetryV2Config(exporter="in_memory")
    tp = providers.build_tracer_provider(cfg)
    preset_logger = OpenTelemetryV2(config=cfg, callback_name="arize", tracer_provider=tp)

    chosen = select_global_otel_v2_logger([object(), preset_logger, object()])
    assert chosen is preset_logger


def test_select_global_otel_v2_logger_prefers_registered_owner_over_list_scan():
    """Selection reuses the canonical owner the factory registered, not whatever
    the ``in_memory_loggers`` scan happens to reach first.

    The factory designates one logger as ``proxy_server.open_telemetry_logger`` the
    moment it builds the first one, and every other v2 path (guardrail, seed,
    phase spans) routes through that owner. With two presets configured, the list
    scan's "first ``OpenTelemetryV2``" is order-dependent and could disagree with
    that owner, publishing one backend's provider as the global while the rest of
    the v2 code emits through another. Passing the registered owner pins the global
    provider to the same logger the rest of the code already uses.
    """
    from litellm.integrations.otel.logger import select_global_otel_v2_logger

    cfg = OpenTelemetryV2Config(exporter="in_memory")
    owner = OpenTelemetryV2(
        config=cfg,
        callback_name="arize",
        tracer_provider=providers.build_tracer_provider(cfg),
    )
    other = OpenTelemetryV2(
        config=cfg,
        callback_name="langfuse_otel",
        tracer_provider=providers.build_tracer_provider(cfg),
    )

    chosen = select_global_otel_v2_logger([other, owner], registered=owner)
    assert chosen is owner


def test_select_global_otel_v2_logger_builds_one_when_none_registered():
    """With no logger registered, selection builds exactly one generic logger so
    the proxy still publishes a provider; it must not return ``None``."""
    from litellm.integrations.otel.logger import select_global_otel_v2_logger

    chosen = select_global_otel_v2_logger([])
    assert isinstance(chosen, OpenTelemetryV2)


def test_publish_global_otel_v2_provider_sets_selected_logger_provider(monkeypatch):
    """The startup publish must set the OTel global provider to the *selected*
    logger's provider (the preset logger that owns every exporter), so the FastAPI
    server span and the gen-ai spans share one provider and one trace.

    Drives the publish step the proxy runs at startup, with the global-setter
    injected so no real global OTel state is mutated. Guards the wiring that a unit
    test would otherwise miss: that the published provider is the selected logger's,
    not some other.
    """
    from litellm.integrations.otel import logger as otel_logger
    from litellm.integrations.otel.logger import publish_global_otel_v2_provider

    monkeypatch.setattr(otel_logger, "_published_v2_provider", None)
    cfg = OpenTelemetryV2Config(exporter="in_memory")
    tp = providers.build_tracer_provider(cfg)
    preset_logger = OpenTelemetryV2(config=cfg, callback_name="arize", tracer_provider=tp)

    published = []
    chosen = publish_global_otel_v2_provider([object(), preset_logger], published.append)

    assert chosen is preset_logger
    assert published == [preset_logger._tracer_provider]


def test_registers_into_litellm_service_callback(monkeypatch):
    """The logger must mutate ``litellm.service_callback`` in place. An empty
    list is falsy, so a ``getattr(..) or []`` would append to a throwaway local
    and service spans (Redis, …) would silently never fire on this logger.
    """
    import litellm

    pytest.importorskip("litellm.proxy.proxy_server")
    monkeypatch.setattr(litellm, "service_callback", [], raising=False)
    cfg = OpenTelemetryV2Config(exporter="in_memory")
    tp = providers.build_tracer_provider(cfg)

    first = OpenTelemetryV2(config=cfg, tracer_provider=tp)
    assert first in litellm.service_callback

    # A second OTel logger sees one is already registered and does not duplicate.
    OpenTelemetryV2(config=cfg, tracer_provider=tp)
    otel_registrations = [
        cb for cb in litellm.service_callback if cb.__class__.__module__.startswith("litellm.integrations.otel")
    ]
    assert len(otel_registrations) == 1


def test_registers_into_litellm_input_callback(monkeypatch):
    """The logger must land in ``litellm.input_callback`` — the list
    ``Logging.pre_call`` iterates to fire ``log_pre_api_call``. Without this the
    boundary hook never runs and the gen-AI span is never opened (the span goes
    completely missing). Deduped like ``service_callback``.
    """
    import litellm

    pytest.importorskip("litellm.proxy.proxy_server")
    monkeypatch.setattr(litellm, "input_callback", [], raising=False)
    cfg = OpenTelemetryV2Config(exporter="in_memory")
    tp = providers.build_tracer_provider(cfg)

    first = OpenTelemetryV2(config=cfg, tracer_provider=tp)
    assert first in litellm.input_callback

    OpenTelemetryV2(config=cfg, tracer_provider=tp)
    otel_registrations = [
        cb for cb in litellm.input_callback if cb.__class__.__module__.startswith("litellm.integrations.otel")
    ]
    assert len(otel_registrations) == 1


def test_registers_into_async_success_and_failure_callbacks(monkeypatch):
    """The logger must self-register into ``litellm._async_success_callback`` and
    ``litellm._async_failure_callback`` — the lists ``Logging.async_success_handler``
    / ``async_failure_handler`` iterate to fire ``async_log_success_event`` /
    ``async_log_failure_event``, where the boundary span is *closed*.

    ``input_callback`` opens the span; these lists close it. Relying only on the
    proxy's ``litellm.callbacks`` fan-out to populate them is not enough: a logger
    that reached litellm via ``service_callback`` / ``success_callback`` (or was
    created after the fan-out ran) is absent from ``litellm.callbacks``, so on a
    pass-through request (which never runs ``function_setup``) the span opens and is
    never ended — the gen-AI span leaks and never exports, while DB/service spans
    still show up. Self-registration here guarantees every open has a close.
    """
    import litellm

    pytest.importorskip("litellm.proxy.proxy_server")
    monkeypatch.setattr(litellm, "_async_success_callback", [], raising=False)
    monkeypatch.setattr(litellm, "_async_failure_callback", [], raising=False)
    cfg = OpenTelemetryV2Config(exporter="in_memory")
    tp = providers.build_tracer_provider(cfg)

    first = OpenTelemetryV2(config=cfg, tracer_provider=tp)
    assert first in litellm._async_success_callback
    assert first in litellm._async_failure_callback

    # Deduped — a second otel logger doesn't double up the close hook.
    OpenTelemetryV2(config=cfg, tracer_provider=tp)
    for callback_list in (
        litellm._async_success_callback,
        litellm._async_failure_callback,
    ):
        otel_registrations = [
            cb for cb in callback_list if cb.__class__.__module__.startswith("litellm.integrations.otel")
        ]
        assert len(otel_registrations) == 1


def test_boundary_span_closes_without_proxy_fanout(monkeypatch):
    """A span opened at ``pre_call`` is still closed and exported when the logger is
    registered ONLY via its own ``__init__`` (no ``litellm.callbacks`` fan-out, as
    happens for a logger configured through ``service_callback``) and the close runs
    through the real ``async_success_handler``.

    Self-registration must wire both ends: the open hook (``input_callback``) and the
    close hook (``_async_success_callback``). If only the open end were wired the span
    would leak — opened but never closed, never exported.
    """
    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging

    pytest.importorskip("litellm.proxy.proxy_server")
    monkeypatch.setattr(litellm, "input_callback", [], raising=False)
    monkeypatch.setattr(litellm, "_async_success_callback", [], raising=False)
    monkeypatch.setattr(litellm, "_async_failure_callback", [], raising=False)
    # Crucially: the logger is NOT in litellm.callbacks, so the proxy fan-out would
    # never reach it. Only __init__ self-registration wires the open + close hooks.
    monkeypatch.setattr(litellm, "callbacks", [], raising=False)

    logger, exporter = _logger()
    logging_obj = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="pt_leak",
        function_id="fn",
    )
    logging_obj.update_environment_variables(
        litellm_params={"metadata": {}},
        optional_params={},
        model="gpt-4o",
    )
    logging_obj.model_call_details["litellm_call_id"] = "pt_leak"
    # pre_call opens the boundary span (logger is in input_callback).
    logging_obj.pre_call(input="hi", api_key="")
    assert "pt_leak" in logger._open_llm_calls
    # The close runs through the real async_success_handler, which iterates
    # _async_success_callback — where the logger self-registered.
    logging_obj.model_call_details["standard_logging_object"] = _payload(litellm_call_id="pt_leak")
    asyncio.run(logging_obj.async_success_handler(result=None, start_time=datetime.now(), end_time=datetime.now()))
    assert "pt_leak" not in logger._open_llm_calls  # carrier closed, not leaked
    (span,) = exporter.get_finished_spans()
    assert span.name == "chat gpt-4o"


# --------------------------------------------------------------------------- #
#  Guardrail span placement: request-level parent + real execution timestamps
# --------------------------------------------------------------------------- #


def _guardrail_entry(*, start, end):
    return {
        "guardrail_name": "openai-moderation",
        "guardrail_mode": "pre_call",
        "guardrail_status": "success",
        "start_time": start,
        "end_time": end,
        "duration": end - start,
    }


def test_guardrail_span_parents_to_ambient_server_span():
    """``emit_guardrail_span`` runs in the request task with the server span
    ambient, so with no explicit anchor set the guardrail span parents to it.
    (Auth already finished, so no phase span is active.)"""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    entry = _guardrail_entry(start=1000.0, end=1000.5)
    try:
        with trace.use_span(server, end_on_exit=False):
            logger.emit_guardrail_span(entry)
    finally:
        server.end()
    g = {s.name: s for s in exporter.get_finished_spans()}["execute_guardrail openai-moderation"]
    assert g.parent.span_id == server.get_span_context().span_id


def test_guardrail_span_uses_actual_execution_timestamps():
    """A pre_call guardrail's span carries its real start/end (from the logging
    entry), so it sorts before the LLM call instead of at emission time."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    entry = _guardrail_entry(start=1700.0, end=1700.25)
    try:
        with trace.use_span(server, end_on_exit=False):
            logger.emit_guardrail_span(entry)
    finally:
        server.end()
    g = {s.name: s for s in exporter.get_finished_spans()}["execute_guardrail openai-moderation"]
    assert g.start_time == to_ns(1700.0)
    assert g.end_time == to_ns(1700.25)


def test_emit_guardrail_span_anchors_to_root_not_ambient_phase_span():
    """With an explicit request-root anchor set, the guardrail span parents to it
    even while a phase span is the active OTel context — the anchor wins over
    ambient, so a guardrail emitted mid-``auth`` is a sibling of the LLM call, not
    a child of ``auth``."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    entry = _guardrail_entry(start=2000.0, end=2000.1)
    with logger.start_phase_span("auth /chat/completions"):
        logger.emit_guardrail_span(entry)
    server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    guard = by_name["execute_guardrail openai-moderation"]
    auth_span = by_name["auth /chat/completions"]
    assert guard.parent.span_id == server.get_span_context().span_id
    assert guard.parent.span_id != auth_span.get_span_context().span_id


def test_module_level_emit_guardrail_span_routes_to_registered_logger(monkeypatch):
    """The module-level entry point custom_guardrail calls routes the entry to the
    single registered v2 logger and emits exactly one span."""
    import litellm.integrations.otel.logger as otel_logger

    logger, exporter = _logger()
    monkeypatch.setattr(otel_logger, "_registered_v2_logger", lambda: logger)

    otel_logger.emit_guardrail_span(_guardrail_entry(start=3000.0, end=3000.2))

    names = [s.name for s in exporter.get_finished_spans()]
    assert names.count("execute_guardrail openai-moderation") == 1


def test_module_level_emit_guardrail_span_noop_without_registered_logger(monkeypatch):
    """No registered v2 logger (SDK path / OTel not configured) → emitting is a
    no-op rather than an error."""
    import litellm.integrations.otel.logger as otel_logger

    monkeypatch.setattr(otel_logger, "_registered_v2_logger", lambda: None)
    otel_logger.emit_guardrail_span(_guardrail_entry(start=1.0, end=2.0))


def test_module_level_emit_guardrail_span_swallows_emit_errors(monkeypatch):
    """Span emission is best-effort: a logger that raises must never propagate out
    of the guardrail-recording path and break guardrail evaluation."""
    import litellm.integrations.otel.logger as otel_logger

    class _Boom:
        def emit_guardrail_span(self, entry):
            raise RuntimeError("emit blew up")

    monkeypatch.setattr(otel_logger, "_registered_v2_logger", lambda: _Boom())
    otel_logger.emit_guardrail_span(_guardrail_entry(start=1.0, end=2.0))


# --------------------------------------------------------------------------- #
#  Metrics: invalid attribute-filter config is visible, not a silent no-op
# --------------------------------------------------------------------------- #


def _emitted_metric_names(reader) -> set:
    data = reader.get_metrics_data()
    if data is None:
        return set()
    return {
        m.name for rm in data.resource_metrics for sm in rm.scope_metrics for m in sm.metrics if any(m.data.data_points)
    }


def _metric_success_kwargs() -> dict:
    return {
        "model": "gpt-4o-mini",
        "call_type": "acompletion",
        "litellm_params": {"custom_llm_provider": "openai"},
        "optional_params": {},
        "response_cost": 0.001,
        "standard_logging_object": {"metadata": {}, "hidden_params": {}},
    }


def test_invalid_metric_filter_logged_once_records_nothing(caplog, monkeypatch):
    """An invalid ``callback_settings.otel.attributes`` (include_list + exclude_list
    both set) must make the operator-fixable config error visible once at ERROR and
    record no metrics — without raising out of the success path and without
    per-request log spam. Mirrors the v1 fix against the silent-no-op failure mode.
    """
    import logging

    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    import litellm

    monkeypatch.setattr(
        litellm,
        "callback_settings",
        {
            "otel": {
                "attributes": {
                    "include_list": ["gen_ai.system"],
                    "exclude_list": ["hidden_params"],
                }
            }
        },
        raising=False,
    )

    cfg = OpenTelemetryV2Config(exporter="in_memory", enable_metrics=True)
    reader = InMemoryMetricReader()
    logger = OpenTelemetryV2(
        config=cfg,
        callback_name="otel",
        tracer_provider=providers.build_tracer_provider(cfg),
        meter_provider=MeterProvider(metric_readers=[reader]),
    )

    start = datetime.now(timezone.utc)
    end = start + timedelta(seconds=1)
    response_obj = {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        # Neither call may raise; the bad filter is caught in the logger.
        asyncio.run(logger.async_log_success_event(_metric_success_kwargs(), response_obj, start, end))
        asyncio.run(logger.async_log_success_event(_metric_success_kwargs(), response_obj, start, end))

    assert _emitted_metric_names(reader) == set()  # nothing recorded
    errors = [r for r in caplog.records if r.levelno == logging.ERROR and "metric filter" in r.getMessage()]
    assert len(errors) == 1  # logged once, second bad record does not re-log


def test_valid_metric_filter_records_six_metrics(monkeypatch):
    """The happy path: with no attribute filter, a successful LLM call records all
    six GenAI histograms, and the token metric keeps its input/output split."""
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    import litellm

    monkeypatch.setattr(litellm, "callback_settings", {}, raising=False)

    cfg = OpenTelemetryV2Config(exporter="in_memory", enable_metrics=True)
    reader = InMemoryMetricReader()
    logger = OpenTelemetryV2(
        config=cfg,
        callback_name="otel",
        tracer_provider=providers.build_tracer_provider(cfg),
        meter_provider=MeterProvider(metric_readers=[reader]),
    )

    start = datetime.now(timezone.utc)
    end = start + timedelta(seconds=2)
    kwargs = _metric_success_kwargs()
    kwargs["api_call_start_time"] = start.timestamp()
    kwargs["completion_start_time"] = (start + timedelta(seconds=0.5)).timestamp()
    kwargs["end_time"] = end.timestamp()
    kwargs["optional_params"] = {"stream": True}
    response_obj = {"usage": {"prompt_tokens": 5, "completion_tokens": 7}}

    asyncio.run(logger.async_log_success_event(kwargs, response_obj, start, end))

    assert _emitted_metric_names(reader) == {
        "gen_ai.client.operation.duration",
        "gen_ai.client.token.usage",
        "gen_ai.usage.cost",
        "gen_ai.server.time_to_first_token",
        "gen_ai.server.time_per_output_token",
        "gen_ai.client.response.duration",
    }

    data = reader.get_metrics_data()
    token_types = {
        dp.attributes.get("gen_ai.token.type")
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
        if m.name == "gen_ai.client.token.usage"
        for dp in m.data.data_points
    }
    assert token_types == {"input", "output"}


def test_metrics_disabled_by_default_records_nothing(monkeypatch):
    """With ``enable_metrics`` off (the default), no meter is built and a success
    event records nothing — the default behavior must stay unchanged."""
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    import litellm

    monkeypatch.setattr(litellm, "callback_settings", {}, raising=False)

    cfg = OpenTelemetryV2Config(exporter="in_memory")  # enable_metrics defaults False
    reader = InMemoryMetricReader()
    logger = OpenTelemetryV2(
        config=cfg,
        callback_name="otel",
        tracer_provider=providers.build_tracer_provider(cfg),
        meter_provider=MeterProvider(metric_readers=[reader]),
    )
    assert logger._metrics_recorder is None

    start = datetime.now(timezone.utc)
    end = start + timedelta(seconds=1)
    asyncio.run(
        logger.async_log_success_event(
            _metric_success_kwargs(),
            {"usage": {"prompt_tokens": 1, "completion_tokens": 1}},
            start,
            end,
        )
    )
    assert _emitted_metric_names(reader) == set()


# --------------------------------------------------------------------------- #
#  Per-request Phoenix project routing (key/team auth metadata)
# --------------------------------------------------------------------------- #


def _phoenix_routing_logger(capture_kind):
    """A Phoenix-shaped logger whose owned exporter is a registered factory kind
    that captures the exporter built per routed header set, so the test can
    assert which destination each span actually exported through."""
    captured = {}

    def factory(spec):
        exporter = InMemorySpanExporter()
        captured[spec.headers] = exporter
        return exporter

    providers.register_exporter_factory(capture_kind, factory)
    cfg = OpenTelemetryV2Config(
        exporters=[
            ExporterSpec(
                kind=capture_kind,
                endpoint="http://phoenix:6006",
                headers="Authorization=Bearer phoenix-key",
                owner="arize_phoenix",
            )
        ]
    )
    default_exporter = InMemorySpanExporter()
    tracer_provider = providers.build_tracer_provider(cfg, exporter=default_exporter)
    logger = OpenTelemetryV2(config=cfg, callback_name="arize_phoenix", tracer_provider=tracer_provider)
    return logger, default_exporter, captured


def test_key_team_auth_metadata_routes_llm_span_to_phoenix_project():
    """The proxy stamps the key/team config into ``user_api_key_auth_metadata``;
    a ``phoenix_project_name`` there must route the LLM span through an exporter
    carrying the ``x-project-name`` header while keeping the preset's auth."""
    logger, default_exporter, captured = _phoenix_routing_logger("capture_route_a")
    auth_md = {"phoenix_project_name": "team-proj"}
    payload = _payload(metadata={"user_api_key_auth_metadata": auth_md})
    kwargs = {
        "standard_logging_object": payload,
        "litellm_params": {"metadata": {"user_api_key_auth_metadata": auth_md}},
    }
    _emit_llm(logger, kwargs)

    assert [s.name for s in default_exporter.get_finished_spans()] == []
    (headers,) = captured
    parsed = providers.parse_headers(headers)
    assert parsed["x-project-name"] == "team-proj"
    assert parsed["authorization"] == "Bearer phoenix-key"
    routed_spans = captured[headers].get_finished_spans()
    assert len(routed_spans) == 1
    assert routed_spans[0].parent is None  # own trace, so Phoenix can route it


def test_client_request_metadata_cannot_route_phoenix_project():
    """A bare ``phoenix_project_name`` in client request metadata (not the
    server-set ``user_api_key_auth_metadata``) must be ignored: the span stays
    on the default tracer and no routed exporter is ever built."""
    logger, default_exporter, captured = _phoenix_routing_logger("capture_route_b")
    payload = _payload(metadata={"phoenix_project_name": "attacker-project"})
    kwargs = {
        "standard_logging_object": payload,
        "litellm_params": {"metadata": {"phoenix_project_name": "attacker-project"}},
    }
    _emit_llm(logger, kwargs)

    assert captured == {}
    assert len(default_exporter.get_finished_spans()) == 1


def test_project_routing_resolves_at_pre_call_before_payload_exists():
    """Production ``pre_call`` runs before the standard logging payload exists,
    so the destination project must resolve from ``litellm_params`` alone — the
    span is created (and its exporter chosen) right there."""
    logger, default_exporter, captured = _phoenix_routing_logger("capture_route_c")
    auth_md = {"phoenix_project_name": "team-proj"}
    litellm_params = {"metadata": {"user_api_key_auth_metadata": auth_md}}
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    with trace.use_span(server, end_on_exit=False):
        logger.log_pre_api_call(
            model="gpt-4o",
            messages=[],
            kwargs={"litellm_call_id": "call_1", "litellm_params": litellm_params},
        )
    server.end()
    assert len(captured) == 1  # routed exporter already built at pre_call

    close_kwargs = {
        "standard_logging_object": _payload(metadata={"user_api_key_auth_metadata": auth_md}),
        "litellm_params": litellm_params,
    }
    asyncio.run(logger.async_log_success_event(close_kwargs, None, None, None))

    (headers,) = captured
    (routed_span,) = captured[headers].get_finished_spans()
    assert routed_span.name == "chat gpt-4o"
    # Phoenix pins a whole trace to one project by its first-arriving span, so
    # the routed span must root its OWN trace, linked back to the request trace.
    assert routed_span.parent is None
    (link,) = routed_span.links
    assert link.context.span_id == server.get_span_context().span_id
    assert all(s.name != "chat gpt-4o" for s in default_exporter.get_finished_spans())


def test_evicted_provider_still_exports_span_opened_before_eviction(monkeypatch):
    """LRU eviction while a routed span is still open must defer the provider
    shutdown: the span opened at ``pre_call`` closes at the later success
    callback and would otherwise be silently dropped instead of exported."""
    from litellm.integrations.otel.plumbing import routing as routing_mod

    monkeypatch.setattr(routing_mod, "_MAX_CACHED_PROVIDERS", 1)
    logger, _default_exporter, captured = _phoenix_routing_logger("capture_evict")
    md_a = {"user_api_key_auth_metadata": {"phoenix_project_name": "proj-a"}}
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    with trace.use_span(server, end_on_exit=False):
        logger.log_pre_api_call(
            model="gpt-4o",
            messages=[],
            kwargs={"litellm_call_id": "call_a", "litellm_params": {"metadata": md_a}},
        )

    # A second project's full call overflows the size-1 LRU and evicts proj-a's
    # provider while call_a's span is still open.
    md_b = {"user_api_key_auth_metadata": {"phoenix_project_name": "proj-b"}}
    _emit_llm(
        logger,
        {
            "standard_logging_object": _payload(litellm_call_id="call_b", metadata=md_b),
            "litellm_params": {"metadata": md_b},
        },
    )

    asyncio.run(
        logger.async_log_success_event(
            {
                "standard_logging_object": _payload(litellm_call_id="call_a", metadata=md_a),
                "litellm_params": {"metadata": md_a},
            },
            None,
            None,
            None,
        )
    )
    server.end()

    headers_a = next(h for h in captured if "proj-a" in h)
    assert [s.name for s in captured[headers_a].get_finished_spans()] == ["chat gpt-4o"]


def test_deferred_pre_call_does_not_churn_tenant_cache(monkeypatch):
    """Deferred ``pre_call`` must not create or LRU-touch a tenant provider.

    ``route_for`` used to run before the recordable-parent check, so a
    thread-pool ``pre_call`` that immediately released its hold still built a
    provider and could evict an idle one. Close re-routes when the span
    actually opens.
    """
    from litellm.integrations.otel.plumbing import routing as routing_mod

    monkeypatch.setattr(routing_mod, "_MAX_CACHED_PROVIDERS", 1)
    shut_down = []
    monkeypatch.setattr(routing_mod, "_shutdown_provider", lambda p: shut_down.append(p))
    logger, _default, captured = _phoenix_routing_logger("capture_deferred_churn")
    md_a = {"user_api_key_auth_metadata": {"phoenix_project_name": "proj-a"}}
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    with trace.use_span(server, end_on_exit=False):
        _emit_llm(
            logger,
            {
                "standard_logging_object": _payload(litellm_call_id="call_a", metadata=md_a),
                "litellm_params": {"metadata": md_a},
            },
            ambient=server,
        )
    assert len(logger._tenant_tracers._providers) == 1
    idle = next(iter(logger._tenant_tracers._providers.values()))
    assert shut_down == []

    md_b = {"user_api_key_auth_metadata": {"phoenix_project_name": "proj-b"}}
    deferred_kwargs = {
        "litellm_call_id": "call_b",
        "standard_logging_object": _payload(litellm_call_id="call_b", metadata=md_b),
        "litellm_params": {"metadata": md_b},
    }
    logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=deferred_kwargs)
    carrier = logger._open_llm_calls["call_b"]
    assert carrier.span is None
    assert carrier.provider is None
    assert list(logger._tenant_tracers._providers.values()) == [idle]
    assert shut_down == []
    assert captured and all("proj-b" not in headers for headers in captured)

    asyncio.run(logger.async_log_success_event(deferred_kwargs, None, None, None))
    server.end()
    headers_b = next(h for h in captured if "proj-b" in h)
    assert [s.name for s in captured[headers_b].get_finished_spans()] == ["chat gpt-4o"]


# --- New Relic team-scoped deferred emit + dedup (no pre_call carrier) --- #


def test_no_span_when_request_never_reached_upstream():
    """A request rejected before the upstream call — at the auth/budget gate, or
    blocked by a pre-call guardrail — carries the ``no upstream call`` marker
    (stamped in ``proxy/utils.py`` before its handlers fire), so the failure log
    produces no phantom CLIENT span even though a payload exists."""
    from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL

    logger, exporter = _logger()
    payload = _payload(
        status="failure",
        error_information={"error_class": "ProxyException", "error_code": "401"},
    )
    kwargs = _kwargs(payload=payload)
    kwargs[LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL] = True
    # No log_pre_api_call: the call never started.
    asyncio.run(logger.async_log_failure_event(kwargs, None, None, None))
    assert exporter.get_finished_spans() == ()  # no phantom LLM span


def test_success_without_pre_call_emits_deferred_span():
    """A team/key-scoped logger is registered as a success callback only, so
    ``pre_call`` never reaches it and no carrier exists. A completed call (it has
    its payload, no ``no upstream call`` marker) must still get its span — the
    deferred branch — or team-scoped destinations receive nothing at all."""
    logger, exporter = _logger()
    # No log_pre_api_call: this logger never receives the input hook. The
    # request-level provider-handoff stamp is present (pre_call ran globally).
    asyncio.run(logger.async_log_success_event({**_kwargs(), "api_call_start_time": 100.0}, None, 100.0, 101.5))
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes.get("gen_ai.operation.name")
    # Start time comes from the callback's start_time, not a bogus zero.
    assert spans[0].start_time == 100_000_000_000
    assert spans[0].end_time == 101_500_000_000


def test_second_close_for_same_call_does_not_duplicate_span():
    """Success and failure can both fire on one logging object for the same call
    id. The first close pops the carrier and finishes the boundary span; the
    second must dedup against it, not fabricate a duplicate through the
    deferred branch."""
    logger, exporter = _logger()
    kwargs = {**_kwargs(), "api_call_start_time": 100.0}
    # Boundary open: the span is born at pre_call under a live server span and
    # closed via finish_span, which never passes through emit()'s dedup.
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    _emit_llm(logger, kwargs, ambient=server)
    server.end()
    llm_before = [s for s in exporter.get_finished_spans() if s.name.startswith("chat")]
    assert len(llm_before) == 1
    # Second close: carrier already popped, payload still present, handoff stamped.
    asyncio.run(logger.async_log_failure_event(kwargs, None, None, None))
    llm_after = [s for s in exporter.get_finished_spans() if s.name.startswith("chat")]
    assert len(llm_after) == 1


def test_failure_without_pre_call_emits_deferred_error_span():
    """A team-scoped logger registered as a failure callback only still gets an
    ERROR span for a real provider failure (payload present, no marker)."""
    from opentelemetry.trace import StatusCode

    logger, exporter = _logger()
    payload = _payload(
        status="failure",
        error_information={"error_class": "RateLimitError", "error_code": "429"},
    )
    asyncio.run(
        logger.async_log_failure_event({**_kwargs(payload=payload), "api_call_start_time": 100.0}, None, None, None)
    )
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.ERROR


def test_boundary_open_with_no_payload_ends_provisional_span():
    """Opened at pre_call but the payload never materialized: the boundary span
    is ended provisionally (no payload attributes) rather than leaked open."""
    logger, exporter = _logger()
    kwargs = _kwargs()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    with trace.use_span(server, end_on_exit=False):
        logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
    asyncio.run(
        logger.async_log_success_event(
            {**kwargs, "standard_logging_object": None, "litellm_call_id": "call_1"}, None, None, None
        )
    )
    server.end()
    llm_spans = [s for s in exporter.get_finished_spans() if s.name.startswith("chat")]
    assert len(llm_spans) == 1
    assert "gen_ai.usage.input_tokens" not in llm_spans[0].attributes


def test_failure_before_provider_handoff_emits_nothing():
    """A failure event whose request never handed off to a provider (router
    pre-call rejection, SDK error before the call, standalone guardrail run)
    has a payload but no ``api_call_start_time``; without a carrier it must not
    fabricate an LLM-call span."""
    logger, exporter = _logger()
    payload = _payload(
        status="failure",
        error_information={"error_class": "RateLimitError", "error_code": "429"},
    )
    asyncio.run(logger.async_log_failure_event(_kwargs(payload=payload), None, None, None))
    assert exporter.get_finished_spans() == ()


def test_provisional_close_then_payload_close_does_not_duplicate():
    """Streaming shape: the success close arrives with no assembled payload (the
    boundary span is ended provisionally), then the failure close arrives with a
    payload for the same call id. Exactly one exported span."""
    logger, exporter = _logger()
    kwargs = {**_kwargs(), "api_call_start_time": 100.0}
    payload = kwargs["standard_logging_object"]
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    with trace.use_span(server, end_on_exit=False):
        logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
    asyncio.run(
        logger.async_log_success_event(
            {**kwargs, "standard_logging_object": None, "litellm_call_id": payload["litellm_call_id"]},
            None,
            None,
            None,
        )
    )
    asyncio.run(logger.async_log_failure_event(kwargs, None, None, None))
    server.end()
    llm_spans = [s for s in exporter.get_finished_spans() if s.name.startswith("chat")]
    assert len(llm_spans) == 1


def test_pipeline_op_count_lands_as_an_int_on_both_metadata_keys():
    """A ``RedisBatch`` flush reports ``call_type=request_redis_batch`` with
    ``event_metadata={"op_count": N}``; the span is ``redis.pipeline`` (no ``[N]`` in the
    name) and the count survives sanitization as an int on the namespaced V2 key and the
    bare V1 key, so a dashboard can sum it."""
    logger, exporter = _logger()
    parent = _service_parent(logger)
    try:
        asyncio.run(
            logger.async_service_success_hook(
                payload=_ServicePayload("redis", "request_redis_batch"),
                parent_otel_span=parent,
                event_metadata={"op_count": 3},
            )
        )
    finally:
        parent.end()
    (span,) = [s for s in exporter.get_finished_spans() if s.name.startswith("redis")]
    assert span.name == "redis.pipeline"
    assert span.attributes[LiteLLM.SERVICE_CALL_TYPE] == "request_redis_batch"
    v2_count = span.attributes[f"{LiteLLM.METADATA_PREFIX}op_count"]
    v1_count = span.attributes["op_count"]
    assert (v2_count, v1_count) == (3, 3)
    assert type(v2_count) is int and type(v1_count) is int


_REDIS_CACHE_MODULES = (
    "litellm/caching/redis_cache.py",
    "litellm/caching/redis_cluster_cache.py",
    "litellm/caching/redis_semantic_cache.py",
    "litellm/caching/dual_cache.py",
)
_NATIVE_REQUEST_BATCHES = "litellm/rust/crates/python-bridge/src/redis/store/request.rs"


def _redis_call_types_emitted_by_the_cache_layer():
    """Every ``call_type`` literal the Redis cache layer hands to the service logger, plus the
    names the native request batches report their flushes under."""
    import re
    from pathlib import Path

    repo = Path(__file__).resolve().parents[4]
    sources = "\n".join((repo / module).read_text() for module in _REDIS_CACHE_MODULES)
    literal = frozenset(re.findall(r'call_type="([a-z_]+)"', sources))
    native_request = (repo / _NATIVE_REQUEST_BATCHES).read_text()
    batch_names = frozenset(re.findall(r'call\(py, "([a-z_]+)"\)', native_request))
    return sorted(literal | batch_names)


def test_no_call_type_the_redis_cache_layer_emits_can_fall_back_to_the_raw_method_name():
    """The ``{service} {call_type}`` branch exists for services without a verb scheme; for Redis
    it must be unreachable, or one trace mixes ``redis.get llm_response`` with ``redis async_get_cache``
    again the moment a cache method is added without a verb."""
    from litellm.integrations.otel.model.payloads import ServiceSpanData
    from litellm.integrations.otel.model.spans import service_span_name

    call_types = _redis_call_types_emitted_by_the_cache_layer()
    assert {"async_get_cache", "async_batch_get_cache", "request_redis_batch", "post_call_redis_batch"} <= set(
        call_types
    )
    fallbacks = [
        call_type
        for call_type in call_types
        if not service_span_name(ServiceSpanData(service_name="redis", call_type=call_type)).startswith("redis.")
    ]
    assert fallbacks == []


def test_deferred_close_starts_at_the_provider_handoff_not_the_logging_objects_birth():
    """A destination logger never sees ``pre_call``, so its copy of ``chat`` is created at
    close. Starting it at the logging object's ``start_time`` makes it span routing and the
    cache lookup; the provider handoff stamp is where the attempt really began."""
    logger, exporter = _logger()
    handoff = datetime(2026, 5, 26, 12, 0, 0, 500000, tzinfo=timezone.utc)
    logging_start = datetime(2026, 5, 26, 12, 0, 0, tzinfo=timezone.utc)
    kwargs = {**_kwargs(), "api_call_start_time": handoff}

    asyncio.run(logger.async_log_success_event(kwargs, None, logging_start, None))

    (span,) = exporter.get_finished_spans()
    assert span.name == "chat gpt-4o"
    assert span.start_time == to_ns(handoff)


def test_a_call_made_inside_a_phase_nests_under_it_and_names_its_purpose():
    """The auto-router classifier is a chat call litellm makes while picking a deployment. It
    belongs under ``route {model_group}``, not beside the caller's own ``chat``, and carries a
    bounded purpose so the two are told apart without reading model names."""
    logger, exporter = _logger()
    root = logger.tracer.start_span("POST /v1/chat/completions", kind=SpanKind.SERVER)
    set_request_root_span(root)
    classifier_kwargs = _kwargs(_payload(model="gpt-4o-mini"))
    classifier_kwargs["litellm_params"]["metadata"][INTERNAL_CALL_ORIGIN_METADATA_KEY] = (
        AUTOROUTER_CLASSIFIER_CALL_ORIGIN
    )

    with trace.use_span(root, end_on_exit=True):
        with logger.start_phase_span("route auto-router") as route:
            _emit_llm(logger, classifier_kwargs)
        _emit_llm(logger, _kwargs())

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    classifier = by_name["chat gpt-4o-mini"]
    assert classifier.parent.span_id == route.get_span_context().span_id
    assert classifier.attributes[LiteLLM.REQUEST_PURPOSE] == AUTOROUTER_CLASSIFIER_CALL_ORIGIN
    assert by_name["route auto-router"].parent.span_id == root.get_span_context().span_id
    provider_call = by_name["chat gpt-4o"]
    assert provider_call.parent.span_id == root.get_span_context().span_id
    assert LiteLLM.REQUEST_PURPOSE not in provider_call.attributes


def test_a_classifier_closed_without_a_carrier_still_nests_under_the_route_phase():
    """A key or team destination logger is a success callback only, so it creates the classifier's
    span at close. That span belongs under ``route {model_group}`` in the destination's trace just as
    it does in the operator's, not beside the routing it was part of."""
    logger, exporter = _logger()
    root = logger.tracer.start_span("POST /v1/chat/completions", kind=SpanKind.SERVER)
    set_request_root_span(root)
    handoff = datetime(2026, 5, 26, 12, 0, 0, tzinfo=timezone.utc)
    classifier_kwargs = {
        **_kwargs(_payload(model="gpt-4o-mini", litellm_call_id="call_classifier")),
        "api_call_start_time": handoff,
    }
    classifier_kwargs["litellm_params"]["metadata"][INTERNAL_CALL_ORIGIN_METADATA_KEY] = (
        AUTOROUTER_CLASSIFIER_CALL_ORIGIN
    )

    with trace.use_span(root, end_on_exit=True):
        with logger.start_phase_span("route auto-router") as route:
            asyncio.run(logger.async_log_success_event(classifier_kwargs, None, None, None))
        asyncio.run(logger.async_log_success_event({**_kwargs(), "api_call_start_time": handoff}, None, None, None))

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert by_name["chat gpt-4o-mini"].parent.span_id == route.get_span_context().span_id
    assert by_name["chat gpt-4o-mini"].attributes[LiteLLM.REQUEST_PURPOSE] == AUTOROUTER_CLASSIFIER_CALL_ORIGIN
    assert by_name["chat gpt-4o"].parent.span_id == root.get_span_context().span_id


@dataclass(frozen=True, slots=True)
class _CrudCallSite:
    location: str
    call_type: str
    table_name: str | None


_GENERIC_CRUD_HELPERS: Final = frozenset({"get_data", "get_generic_data", "insert_data", "update_data", "delete_data"})
_PRISMA_RECEIVERS: Final = frozenset({"self", "db"})
_SOURCE_ROOTS: Final = ("litellm", "enterprise", "litellm-proxy-extras")


def _declared_table(call: ast.Call, call_type: str) -> str | None:
    """The table the call names: a literal ``table_name``, else the lookup key the
    ``PrismaClient`` CRUD helpers and ``@log_db_metrics`` both infer it from."""
    from litellm.proxy.db.log_db_metrics import _DEFAULT_TABLE_BY_KWARG, _PRISMA_CLIENT_CRUD

    by_arg: Final = {keyword.arg: keyword.value for keyword in call.keywords}
    literal: Final = by_arg.get("table_name")
    if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
        return literal.value
    if call_type not in _PRISMA_CLIENT_CRUD:
        return None
    return next((table for key, table in _DEFAULT_TABLE_BY_KWARG.items() if key in by_arg), None)


def _is_prisma_crud_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    if node.func.attr not in _GENERIC_CRUD_HELPERS:
        return False
    receiver: Final = ast.unparse(node.func.value)
    return receiver in _PRISMA_RECEIVERS or receiver.endswith("prisma_client")


def _crud_call_sites_in(path: Path, repo: Path) -> tuple[_CrudCallSite, ...]:
    tree: Final = ast.parse(path.read_text(encoding="utf-8"))
    return tuple(
        _CrudCallSite(
            location=f"{path.relative_to(repo)}:{node.lineno}",
            call_type=node.func.attr,
            table_name=_declared_table(node, node.func.attr),
        )
        for node in ast.walk(tree)
        if _is_prisma_crud_call(node) and isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    )


def _source_files(repo: Path) -> tuple[Path, ...]:
    roots: Final = (repo / root for root in _SOURCE_ROOTS)
    files: Final = (path for root in roots for path in root.rglob("*.py"))  # comprehension-ok: flatten
    return tuple(path for path in files if "tests" not in path.parts and "node_modules" not in path.parts)


def test_every_prisma_crud_call_site_names_a_known_table_so_no_half_named_postgres_span_ships():
    """``PrismaClient.get_data`` and friends dispatch on ``table_name``, and so does the span
    name. A call site that leaves it out would render the legacy ``postgres get_data`` with no
    table, so every direct call in the proxy sources must name one, as a literal the schema
    knows or through a lookup key the helper infers it from, and render ``postgres.{verb} LiteLLM_*``."""
    from litellm.integrations.otel.model.payloads import ServiceSpanData
    from litellm.integrations.otel.model.spans import _PRISMA_MODEL_BY_TABLE_NAME, service_span_name

    repo = Path(__file__).resolve().parents[4]
    per_file = (_crud_call_sites_in(path, repo) for path in _source_files(repo))
    sites = tuple(site for sites_in_file in per_file for site in sites_in_file)  # comprehension-ok: flatten
    found_helpers: Final = {site.call_type for site in sites}
    assert found_helpers == _GENERIC_CRUD_HELPERS, f"the scan lost the PrismaClient call sites: {sites}"

    unresolved = [site for site in sites if site.table_name not in _PRISMA_MODEL_BY_TABLE_NAME]
    assert unresolved == [], f"PrismaClient CRUD calls whose table the schema cannot resolve: {unresolved}"

    rendered = {
        site.location: service_span_name(
            ServiceSpanData(
                service_name="postgres", call_type=site.call_type, event_metadata={"table_name": site.table_name}
            )
        )
        for site in sites
    }
    half_named = {
        location: name
        for location, name in rendered.items()
        if re.fullmatch(r"postgres\.(select|insert|update|delete) LiteLLM_\w+", name) is None
    }
    assert half_named == {}, half_named


def test_the_prisma_crud_scan_finds_every_receiver_and_table_form_and_reports_a_missing_table(tmp_path: Path) -> None:
    from litellm.integrations.otel.model.spans import _PRISMA_MODEL_BY_TABLE_NAME

    sources: Final = {
        "litellm/proxy/calls.py": (
            'prisma_client.get_data(token="t")\n'
            'self.update_data(team_id="t", data={})\n'
            'db.delete_data(user_id="u")\n'
            'proxy_server.prisma_client.insert_data(data={}, table_name="spend")\n'
            'prisma_client.get_generic_data(key="k", value="v", table_name="config")\n'
            "prisma_client.insert_data(data={})\n"
            'self.get_data(query_type="find_all")\n'
            'cache.get_data(token="t")\n'
            "prisma_client.connect()\n"
        ),
        "enterprise/hooks.py": 'prisma_client.get_data(user_id="u")\n',
        "litellm-proxy-extras/extras.py": 'db.update_data(token="t", data={})\n',
        "litellm/tests/ignored.py": "prisma_client.insert_data(data={})\n",
        "litellm/ui/node_modules/ignored.py": "prisma_client.insert_data(data={})\n",
    }
    for relative, text in sources.items():
        path: Final = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    per_file: Final = (_crud_call_sites_in(path, tmp_path) for path in _source_files(tmp_path))
    sites: Final = tuple(site for sites_in_file in per_file for site in sites_in_file)  # comprehension-ok: flatten

    assert {(site.location, site.call_type, site.table_name) for site in sites} == {
        ("litellm/proxy/calls.py:1", "get_data", "key"),
        ("litellm/proxy/calls.py:2", "update_data", "team"),
        ("litellm/proxy/calls.py:3", "delete_data", "user"),
        ("litellm/proxy/calls.py:4", "insert_data", "spend"),
        ("litellm/proxy/calls.py:5", "get_generic_data", "config"),
        ("litellm/proxy/calls.py:6", "insert_data", None),
        ("litellm/proxy/calls.py:7", "get_data", None),
        ("enterprise/hooks.py:1", "get_data", "user"),
        ("litellm-proxy-extras/extras.py:1", "update_data", "key"),
    }
    unresolved: Final = sorted(site.location for site in sites if site.table_name not in _PRISMA_MODEL_BY_TABLE_NAME)
    assert unresolved == ["litellm/proxy/calls.py:6", "litellm/proxy/calls.py:7"]


# --------------------------------------------------------------------------- #
#  server_span_metadata_keys
# --------------------------------------------------------------------------- #

_SERVER_SPAN_KEYS: Final = ("spend_logs_metadata.decision", "spend_logs_metadata.detail.rule")
_STAMPED_PREFIX: Final = "litellm.spend_logs_metadata."


def _registered_logger_listing(
    monkeypatch: pytest.MonkeyPatch, keys: tuple[str, ...]
) -> tuple[OpenTelemetryV2, InMemorySpanExporter]:
    from litellm.proxy import proxy_server

    logger, exporter = _logger(config=OpenTelemetryV2Config(exporter="in_memory", server_span_metadata_keys=keys))
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", logger)
    return logger, exporter


def _stamped_spend_logs_metadata(span: ReadableSpan) -> dict[str, object]:
    return {name: value for name, value in (span.attributes or {}).items() if "spend_logs_metadata" in name}


@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
def test_listed_spend_logs_metadata_is_stamped_on_the_server_span_alone(monkeypatch: pytest.MonkeyPatch, field: str):
    from litellm.integrations.otel import runtime

    logger, exporter = _registered_logger_listing(monkeypatch, _SERVER_SPAN_KEYS)
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    values: Final = {"decision": "allow", "detail": {"rule": "pii", "score": 0.5}, "private": "unlisted"}
    with trace.use_span(server, end_on_exit=False), logger.start_phase_span("auth /chat/completions"):
        runtime.stamp_server_span_metadata({"model": "gpt-4o", field: {"spend_logs_metadata": values}})
    server.end()

    by_name: Final = {span.name: span for span in exporter.get_finished_spans()}
    assert _stamped_spend_logs_metadata(by_name[LITELLM_PROXY_REQUEST_SPAN_NAME]) == {
        _STAMPED_PREFIX + "decision": "allow",
        _STAMPED_PREFIX + "detail.rule": "pii",
    }
    assert _stamped_spend_logs_metadata(by_name["auth /chat/completions"]) == {}


def test_a_later_stamp_replaces_the_value_and_adds_the_keys_written_since(monkeypatch: pytest.MonkeyPatch):
    from litellm.integrations.otel import runtime

    logger, exporter = _registered_logger_listing(monkeypatch, _SERVER_SPAN_KEYS)
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    data: Final[dict[str, dict[str, dict[str, object]]]] = {
        "metadata": {"spend_logs_metadata": {"decision": "pending"}}
    }
    runtime.stamp_server_span_metadata(data)
    data["metadata"]["spend_logs_metadata"].update({"decision": "block", "detail": {"rule": "secrets"}})
    runtime.stamp_server_span_metadata(data)
    server.end()

    (span,) = exporter.get_finished_spans()
    assert _stamped_spend_logs_metadata(span) == {
        _STAMPED_PREFIX + "decision": "block",
        _STAMPED_PREFIX + "detail.rule": "secrets",
    }


@pytest.mark.parametrize(
    "values,stamped",
    [
        ({"decision": "x" * 128}, {_STAMPED_PREFIX + "decision": "x" * 128}),
        (
            {"decision": "x" * 4096, "detail": {"rule": "pii"}},
            {_STAMPED_PREFIX + "decision": "x" * 4096, _STAMPED_PREFIX + "detail.rule": "pii"},
        ),
        (
            {"decision": 3, "detail": {"rule": False}},
            {_STAMPED_PREFIX + "decision": "3", _STAMPED_PREFIX + "detail.rule": "False"},
        ),
        ({"decision": ["allow"], "detail": {"rule": {"id": "pii"}}}, {}),
        ({"decision": "", "detail": "not-an-object"}, {}),
        ({"detail": {"rule": "pii"}, "detail.rule": "forged"}, {_STAMPED_PREFIX + "detail.rule": "pii"}),
        ({"detail.rule": "forged"}, {}),
        ({"other": "allow"}, {}),
        ("decision=allow", {}),
        (None, {}),
    ],
)
def test_server_span_metadata_values_that_are_stamped(
    monkeypatch: pytest.MonkeyPatch, values: object, stamped: dict[str, object]
):
    from litellm.integrations.otel import runtime

    logger, exporter = _registered_logger_listing(monkeypatch, _SERVER_SPAN_KEYS)
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    runtime.stamp_server_span_metadata({"metadata": {"spend_logs_metadata": values}})
    server.end()

    (span,) = exporter.get_finished_spans()
    assert _stamped_spend_logs_metadata(span) == stamped


def test_a_request_that_turned_logging_off_with_no_log_is_not_stamped(monkeypatch: pytest.MonkeyPatch):
    from litellm.integrations.otel import runtime
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[],
        stream=False,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="no-log-call",
        function_id="no-log-fn",
    )
    logging_obj.model_call_details["litellm_params"] = {"no-log": True}
    logger, exporter = _registered_logger_listing(monkeypatch, _SERVER_SPAN_KEYS)
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    runtime.stamp_server_span_metadata(
        {"metadata": {"spend_logs_metadata": {"decision": "allow"}}, "litellm_logging_obj": logging_obj}
    )
    server.end()

    (span,) = exporter.get_finished_spans()
    assert _stamped_spend_logs_metadata(span) == {}


def test_a_stamp_that_fails_is_logged_and_does_not_raise(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from litellm.integrations.otel import logger as v2_logger
    from litellm.integrations.otel import runtime

    def broken(scope: object, key: str) -> object:
        raise RuntimeError("unreadable metadata")

    monkeypatch.setattr(v2_logger, "get_nested_value", broken)
    logger, exporter = _registered_logger_listing(monkeypatch, _SERVER_SPAN_KEYS)
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        runtime.stamp_server_span_metadata({"metadata": {"spend_logs_metadata": {"decision": "allow"}}})
    server.end()

    (span,) = exporter.get_finished_spans()
    assert _stamped_spend_logs_metadata(span) == {}
    assert any("stamping the server span failed" in record.message for record in caplog.records)


def test_the_sdk_attribute_length_limit_caps_a_stamped_value(monkeypatch: pytest.MonkeyPatch):
    from litellm.integrations.otel import runtime

    monkeypatch.setenv("OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT", "16")
    logger, exporter = _registered_logger_listing(monkeypatch, _SERVER_SPAN_KEYS)
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    runtime.stamp_server_span_metadata({"metadata": {"spend_logs_metadata": {"decision": "x" * 4096}}})
    server.end()

    (span,) = exporter.get_finished_spans()
    assert _stamped_spend_logs_metadata(span) == {_STAMPED_PREFIX + "decision": "x" * 16}


def test_an_escaped_dot_reads_the_key_that_holds_the_dot(monkeypatch: pytest.MonkeyPatch):
    from litellm.integrations.otel import runtime

    logger, exporter = _registered_logger_listing(monkeypatch, ("spend_logs_metadata.detail\\.rule",))
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    runtime.stamp_server_span_metadata(
        {"metadata": {"spend_logs_metadata": {"detail.rule": "literal", "detail": {"rule": "nested"}}}}
    )
    server.end()

    (span,) = exporter.get_finished_spans()
    assert _stamped_spend_logs_metadata(span) == {_STAMPED_PREFIX + "detail\\.rule": "literal"}


def test_no_listed_key_stamps_nothing(monkeypatch: pytest.MonkeyPatch):
    from litellm.integrations.otel import runtime

    logger, exporter = _registered_logger_listing(monkeypatch, ())
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    runtime.stamp_server_span_metadata({"metadata": {"spend_logs_metadata": {"decision": "allow"}}})
    server.end()

    (span,) = exporter.get_finished_spans()
    assert dict(span.attributes or {}) == {}


def test_stamp_after_the_server_span_ended_is_dropped_without_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from litellm.integrations.otel import runtime

    logger, exporter = _registered_logger_listing(monkeypatch, _SERVER_SPAN_KEYS)
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    server.end()
    with caplog.at_level(logging.WARNING):
        runtime.stamp_server_span_metadata({"metadata": {"spend_logs_metadata": {"decision": "allow"}}})

    (span,) = exporter.get_finished_spans()
    assert dict(span.attributes or {}) == {}
    assert [record.message for record in caplog.records] == []


@pytest.mark.parametrize(
    "passed_auth,stamped",
    [(True, {_STAMPED_PREFIX + "decision": "block"}), (False, {})],
    ids=["passed auth", "refused at auth"],
)
def test_failed_request_carries_the_listed_spend_logs_metadata_only_once_auth_passed(
    monkeypatch: pytest.MonkeyPatch, passed_auth: bool, stamped: dict[str, object]
):
    from litellm.proxy._types import UserAPIKeyAuth

    logger, exporter = _registered_logger_listing(monkeypatch, _SERVER_SPAN_KEYS)
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)

    async def fail() -> None:
        REQUEST_AUTH.set(UserAPIKeyAuth() if passed_auth else None)
        await logger.async_post_call_failure_hook(
            request_data={"litellm_metadata": {"spend_logs_metadata": {"decision": "block"}}},
            original_exception=_proxy_exc("blocked", 400),
            user_api_key_dict=UserAPIKeyAuth(),
        )

    asyncio.run(fail())
    server.end()

    (span,) = exporter.get_finished_spans()
    assert _stamped_spend_logs_metadata(span) == stamped
    assert span.attributes["litellm.provider.error.code"] == "400"


def test_a_failed_request_sent_with_no_log_is_not_stamped(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy._types import UserAPIKeyAuth

    logger, exporter = _registered_logger_listing(monkeypatch, _SERVER_SPAN_KEYS)
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)

    async def fail() -> None:
        REQUEST_AUTH.set(UserAPIKeyAuth())
        await logger.async_post_call_failure_hook(
            request_data={"no-log": True, "metadata": {"spend_logs_metadata": {"decision": "block"}}},
            original_exception=_proxy_exc("blocked", 400),
            user_api_key_dict=UserAPIKeyAuth(),
        )

    asyncio.run(fail())
    server.end()

    (span,) = exporter.get_finished_spans()
    assert _stamped_spend_logs_metadata(span) == {}
    assert span.attributes["litellm.provider.error.code"] == "400"


def test_a_failed_request_gets_the_registered_loggers_list_like_a_successful_one(monkeypatch: pytest.MonkeyPatch):
    from litellm.integrations.otel import runtime
    from litellm.proxy._types import UserAPIKeyAuth

    registered, exporter = _registered_logger_listing(monkeypatch, ("spend_logs_metadata.decision",))
    other, _ = _logger(
        config=OpenTelemetryV2Config(
            exporter="in_memory", server_span_metadata_keys=("spend_logs_metadata.detail.rule",)
        )
    )
    request_data: Final = {"metadata": {"spend_logs_metadata": {"decision": "block", "detail": {"rule": "pii"}}}}

    def served(failed: bool) -> dict[str, object]:
        server: Final = registered._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
        set_request_root_span(server)

        async def fail() -> None:
            REQUEST_AUTH.set(UserAPIKeyAuth())
            for logger in (registered, other):
                await logger.async_post_call_failure_hook(
                    request_data=request_data,
                    original_exception=_proxy_exc("blocked", 400),
                    user_api_key_dict=UserAPIKeyAuth(),
                )

        if failed:
            asyncio.run(fail())
        else:
            runtime.stamp_server_span_metadata(request_data)
        server.end()
        return _stamped_spend_logs_metadata(exporter.get_finished_spans()[-1])

    assert served(failed=True) == served(failed=False) == {_STAMPED_PREFIX + "decision": "block"}


class _RewritesAfterTheCall(CustomLogger):
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        logged = data["metadata"]["spend_logs_metadata"]
        logged["decision"] = "block"
        del logged["detail"]


class _WritesAtStreamEnd(CustomLogger):
    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        async for chunk in response:
            yield chunk
        request_data["metadata"]["spend_logs_metadata"]["decision"] = "block"


async def _two_chunks() -> AsyncIterator[str]:
    yield "first"
    yield "second"


def _request_writing_allow() -> dict[str, dict[str, dict[str, object]]]:
    return {"metadata": {"spend_logs_metadata": {"decision": "allow", "detail": {"rule": "pii"}}}}


def _stamped_after(
    monkeypatch: pytest.MonkeyPatch, callbacks: list[CustomLogger], drive: Callable[[], object]
) -> dict[str, object]:
    import litellm
    from litellm.proxy.utils import ProxyLogging

    logger, exporter = _registered_logger_listing(monkeypatch, _SERVER_SPAN_KEYS)
    monkeypatch.setattr(litellm, "callbacks", callbacks)
    ProxyLogging._callback_capabilities_cache.clear()
    server: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    set_request_root_span(server)
    asyncio.run(drive())
    server.end()
    ProxyLogging._callback_capabilities_cache.clear()
    (span,) = exporter.get_finished_spans()
    return _stamped_spend_logs_metadata(span)


def test_post_call_success_hook_stamps_what_the_post_call_callbacks_leave(monkeypatch: pytest.MonkeyPatch):
    from litellm.caching.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.utils import ModelResponse

    async def drive() -> None:
        await ProxyLogging(user_api_key_cache=DualCache()).post_call_success_hook(
            data=_request_writing_allow(), response=ModelResponse(), user_api_key_dict=UserAPIKeyAuth()
        )

    assert _stamped_after(monkeypatch, [_RewritesAfterTheCall()], drive) == {_STAMPED_PREFIX + "decision": "block"}


@pytest.mark.parametrize(
    "callbacks,stamped",
    [
        ([], {_STAMPED_PREFIX + "decision": "allow", _STAMPED_PREFIX + "detail.rule": "pii"}),
        ([_WritesAtStreamEnd()], {_STAMPED_PREFIX + "decision": "block", _STAMPED_PREFIX + "detail.rule": "pii"}),
    ],
    ids=["no stream hook", "hook writes at stream end"],
)
def test_stream_end_stamps_what_the_stream_hooks_leave(
    monkeypatch: pytest.MonkeyPatch, callbacks: list[CustomLogger], stamped: dict[str, object]
):
    from litellm.caching.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging

    async def drive() -> None:
        async for _ in ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
            user_api_key_dict=UserAPIKeyAuth(), response=_two_chunks(), request_data=_request_writing_allow()
        ):
            pass

    assert _stamped_after(monkeypatch, callbacks, drive) == stamped


async def _two_chat_chunks() -> AsyncIterator[dict[str, object]]:
    yield {"choices": [{"index": 0, "delta": {"content": "Hello"}}]}
    yield {"choices": [{"index": 0, "delta": {"content": " world"}}]}


def test_a_chat_stream_no_hook_wraps_stamps_at_its_end(monkeypatch: pytest.MonkeyPatch):
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))

    async def drive() -> None:
        async for _ in proxy_server.async_data_generator(
            _two_chat_chunks(), UserAPIKeyAuth(), _request_writing_allow()
        ):
            pass

    assert _stamped_after(monkeypatch, [], drive) == {
        _STAMPED_PREFIX + "decision": "allow",
        _STAMPED_PREFIX + "detail.rule": "pii",
    }


def test_relayed_event_stream_stamps_at_its_end(monkeypatch: pytest.MonkeyPatch):
    from litellm.caching.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging

    async def drive() -> None:
        async for _ in ProxyLogging(user_api_key_cache=DualCache()).async_post_call_event_stream_iterator_hook(
            response=_two_chunks(),
            user_api_key_dict=UserAPIKeyAuth(),
            request_data=_request_writing_allow(),
            guardrails=(),
        ):
            pass

    assert _stamped_after(monkeypatch, [], drive) == {
        _STAMPED_PREFIX + "decision": "allow",
        _STAMPED_PREFIX + "detail.rule": "pii",
    }
