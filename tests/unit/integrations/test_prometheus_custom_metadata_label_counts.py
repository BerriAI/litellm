import asyncio
import contextlib
import logging
import sys
from collections.abc import Awaitable, Callable, Iterator, Mapping
from typing import Final, TypeAlias

import pytest
from fastapi import HTTPException
from prometheus_client import REGISTRY

import litellm
from litellm.constants import LOGGING_WORKER_MAX_TIME_PER_COROUTINE
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.request_auth_context import REQUEST_AUTH
from litellm.responses.streaming_iterator import drain_logging_tasks


def _clear_prometheus_registry() -> None:
    collectors = list(REGISTRY._collector_to_names.keys())
    for collector in collectors:
        REGISTRY.unregister(collector)


def _create_prometheus_logger_with_custom_labels(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        litellm,
        "custom_prometheus_metadata_labels",
        ["metadata.department", "metadata.environment"],
    )
    _clear_prometheus_registry()
    return PrometheusLogger()


def _standard_logging_payload_with_requester_metadata() -> dict:
    return {
        "model_id": "model-123",
        "model_group": "gpt-4o-mini",
        "api_base": "https://api.openai.com",
        "custom_llm_provider": "openai",
        "metadata": {
            "user_api_key_hash": "test-hash",
            "user_api_key_alias": "test-alias",
            "user_api_key_team_id": "test-team",
            "user_api_key_team_alias": "test-team-alias",
            "user_api_key_user_id": "test-user",
            "user_api_key_user_email": "test@example.com",
            "user_api_key_org_id": None,
            "requester_metadata": {
                "department": "engineering",
                "environment": "production",
            },
            "user_api_key_auth_metadata": None,
            "spend_logs_metadata": None,
        },
        "request_tags": [],
        "completion_tokens": 0,
        "total_tokens": 0,
        "response_cost": 0,
    }


def _metric_samples(metric_name: str):
    return [sample for metric in REGISTRY.collect() for sample in metric.samples if sample.name == metric_name]


@pytest.mark.asyncio
async def test_async_log_failure_event_accepts_custom_metadata_labels(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    prometheus_logger = _create_prometheus_logger_with_custom_labels(monkeypatch)
    kwargs = {
        "model": "gpt-4o-mini",
        "litellm_params": {
            "metadata": {
                "user_api_key_end_user_id": "test-end-user",
            }
        },
        "standard_logging_object": _standard_logging_payload_with_requester_metadata(),
    }

    with caplog.at_level(logging.ERROR):
        await prometheus_logger.async_log_failure_event(
            kwargs=kwargs,
            response_obj=None,
            start_time=None,
            end_time=None,
        )

    assert "Incorrect label count" not in caplog.text
    samples = _metric_samples("litellm_llm_api_failed_requests_metric_total")
    assert any(
        sample.labels.get("metadata_department") == "engineering"
        and sample.labels.get("metadata_environment") == "production"
        for sample in samples
    )


def test_virtual_key_rate_limit_metrics_accept_custom_metadata_labels(
    monkeypatch: pytest.MonkeyPatch,
):
    prometheus_logger = _create_prometheus_logger_with_custom_labels(monkeypatch)
    metadata = {
        "model_group": "gpt-4o-mini",
        "litellm-key-remaining-requests-gpt-4o-mini": 3,
        "litellm-key-remaining-tokens-gpt-4o-mini": 200,
    }
    kwargs = {
        "litellm_params": {
            "metadata": metadata,
        },
        "standard_logging_object": _standard_logging_payload_with_requester_metadata(),
    }

    prometheus_logger._set_virtual_key_rate_limit_metrics(
        user_api_key="test-hash",
        user_api_key_alias="test-alias",
        kwargs=kwargs,
        metadata=metadata,
        model_id="model-123",
    )

    samples = _metric_samples("litellm_remaining_api_key_requests_for_model")
    assert any(
        sample.labels.get("metadata_department") == "engineering"
        and sample.labels.get("metadata_environment") == "production"
        and sample.value == 3
        for sample in samples
    )


def test_virtual_key_rate_limit_metrics_preserve_zero_remaining_values(
    monkeypatch: pytest.MonkeyPatch,
):
    prometheus_logger = _create_prometheus_logger_with_custom_labels(monkeypatch)
    metadata = {
        "model_group": "gpt-4o-mini",
        "litellm-key-remaining-requests-gpt-4o-mini": 0,
        "litellm-key-remaining-tokens-gpt-4o-mini": 0,
    }
    kwargs = {
        "litellm_params": {
            "metadata": metadata,
        },
        "standard_logging_object": _standard_logging_payload_with_requester_metadata(),
    }

    prometheus_logger._set_virtual_key_rate_limit_metrics(
        user_api_key="test-hash",
        user_api_key_alias="test-alias",
        kwargs=kwargs,
        metadata=metadata,
        model_id="model-123",
    )

    request_samples = _metric_samples("litellm_remaining_api_key_requests_for_model")
    token_samples = _metric_samples("litellm_remaining_api_key_tokens_for_model")

    assert any(sample.value == 0 for sample in request_samples)
    assert any(sample.value == 0 for sample in token_samples)
    assert not any(sample.value == sys.maxsize for sample in request_samples)
    assert not any(sample.value == sys.maxsize for sample in token_samples)


_FallbackEvent: TypeAlias = Callable[[PrometheusLogger, str, dict[str, object], Exception], Awaitable[None]]
_FALLBACK_METADATA_LABELS: Final = (
    "metadata.caller_agent",
    "metadata.owner",
    "metadata.org.unit",
    "metadata.user_api_key_team_alias",
    "metadata.is_silent_experiment",
)
_FALLBACK_EVENTS: Final = (
    pytest.param(
        PrometheusLogger.log_success_fallback_event, "litellm_deployment_successful_fallbacks_total", id="success"
    ),
    pytest.param(
        PrometheusLogger.log_failure_fallback_event, "litellm_deployment_failed_fallbacks_total", id="failure"
    ),
)


@pytest.fixture
def fallback_logger(monkeypatch: pytest.MonkeyPatch) -> Iterator[PrometheusLogger]:
    monkeypatch.setattr(litellm, "custom_prometheus_metadata_labels", list(_FALLBACK_METADATA_LABELS))
    monkeypatch.setattr(litellm, "custom_prometheus_tags", ["prod"])
    _clear_prometheus_registry()
    yield PrometheusLogger()
    _clear_prometheus_registry()


async def _log_fallback(logger: PrometheusLogger, event: _FallbackEvent, kwargs: Mapping[str, object]) -> None:
    exception: Final = litellm.RateLimitError("boom", llm_provider="openai", model="model-a")
    await event(logger, "model-a", dict(kwargs), exception)


def _only_sample_labels(metric_name: str) -> Mapping[str, str]:
    samples: Final = _metric_samples(metric_name)
    assert [sample.value for sample in samples] == [1.0]
    return samples[0].labels


_UNSET: Final = {
    "metadata_caller_agent": "None",
    "metadata_owner": "None",
    "metadata_org_unit": "None",
    "metadata_user_api_key_team_alias": "None",
    "metadata_is_silent_experiment": "None",
}


def _custom_label_values(labels: Mapping[str, str]) -> Mapping[str, str]:
    return {name: labels[name] for name in _UNSET}


@pytest.mark.parametrize(("event", "metric_name"), _FALLBACK_EVENTS)
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        pytest.param(
            {"spend_logs_metadata": {"caller_agent": "triage"}},
            {**_UNSET, "metadata_caller_agent": "triage"},
            id="spend-logs-metadata-header",
        ),
        pytest.param(
            {
                "user_api_key_team_alias": "team-a",
                "requester_metadata": {"owner": "requester"},
                "user_api_key_auth_metadata": {"caller_agent": "auth"},
                "spend_logs_metadata": {"org": {"unit": "search"}},
            },
            {
                **_UNSET,
                "metadata_caller_agent": "auth",
                "metadata_owner": "requester",
                "metadata_org_unit": "search",
                "metadata_user_api_key_team_alias": "team-a",
            },
            id="every-source-and-dotted-key",
        ),
        pytest.param(
            {
                "requester_metadata": {"owner": "requester"},
                "user_api_key_auth_metadata": {"owner": "auth"},
                "spend_logs_metadata": {"owner": "spend"},
            },
            {**_UNSET, "metadata_owner": "spend"},
            id="spend-logs-wins",
        ),
        pytest.param(
            {"requester_metadata": {"owner": "requester"}, "user_api_key_auth_metadata": {"owner": "auth"}},
            {**_UNSET, "metadata_owner": "auth"},
            id="auth-beats-requester",
        ),
        pytest.param({"metadata": {"owner": "sdk"}}, {**_UNSET, "metadata_owner": "sdk"}, id="sdk-nested-metadata"),
        pytest.param({"caller_agent": "raw"}, _UNSET, id="unknown-top-level-key"),
        pytest.param({"spend_logs_metadata": None}, _UNSET, id="null-spend-logs"),
        pytest.param({"spend_logs_metadata": '{"caller_agent": "triage"}'}, _UNSET, id="string-spend-logs"),
        pytest.param({"spend_logs_metadata": ["triage"]}, _UNSET, id="list-spend-logs"),
        pytest.param({"spend_logs_metadata": {"caller_agent": 7}}, _UNSET, id="non-string-value"),
        pytest.param({"spend_logs_metadata": {"org": "flat"}}, _UNSET, id="dotted-key-through-scalar"),
        pytest.param(
            {"is_silent_experiment": True, "spend_logs_metadata": {"is_silent_experiment": "true"}},
            _UNSET,
            id="client-cannot-set-silent-experiment",
        ),
    ],
)
@pytest.mark.asyncio
async def test_fallback_metrics_label_custom_metadata_like_request_metrics(
    fallback_logger: PrometheusLogger,
    event: _FallbackEvent,
    metric_name: str,
    metadata: Mapping[str, object],
    expected: Mapping[str, str],
):
    await _log_fallback(fallback_logger, event, {"model": "model-b", "metadata": metadata})

    assert _custom_label_values(_only_sample_labels(metric_name)) == expected


@pytest.mark.parametrize(("event", "metric_name"), _FALLBACK_EVENTS)
@pytest.mark.asyncio
async def test_fallback_metrics_keep_builtin_labels_and_tags_next_to_custom_metadata(
    fallback_logger: PrometheusLogger, event: _FallbackEvent, metric_name: str
):
    kwargs: Final = {
        "model": "model-b",
        "tags": ["prod"],
        "metadata": {
            "user_api_key_alias": "key-alias",
            "user_api_key_team_id": "team-1",
            "spend_logs_metadata": {"caller_agent": "triage"},
        },
    }

    await _log_fallback(fallback_logger, event, kwargs)

    labels: Final = _only_sample_labels(metric_name)
    assert labels["metadata_caller_agent"] == "triage"
    assert labels["tag_prod"] == "true"
    assert labels["fallback_model"] == "model-b"
    assert labels["api_key_alias"] == "key-alias"
    assert labels["team"] == "team-1"
    assert labels["exception_status"] == "429"
    assert labels["exception_class"] == "Openai.RateLimitError"


@pytest.mark.parametrize(("event", "metric_name"), _FALLBACK_EVENTS)
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize(("tags", "expected"), [(["prod"], "true"), (["dev"], "false")])
@pytest.mark.asyncio
async def test_fallback_metrics_read_the_tags_the_proxy_keeps_in_metadata(
    fallback_logger: PrometheusLogger,
    event: _FallbackEvent,
    metric_name: str,
    metadata_key: str,
    tags: list[str],
    expected: str,
):
    await _log_fallback(fallback_logger, event, {"model": "model-b", metadata_key: {"tags": tags}})

    assert _only_sample_labels(metric_name)["tag_prod"] == expected


@pytest.mark.parametrize(("event", "metric_name"), _FALLBACK_EVENTS)
@pytest.mark.asyncio
async def test_fallback_metrics_read_litellm_metadata_when_present(
    fallback_logger: PrometheusLogger, event: _FallbackEvent, metric_name: str
):
    kwargs: Final = {
        "model": "model-b",
        "metadata": {"spend_logs_metadata": {"caller_agent": "openai-metadata"}},
        "litellm_metadata": {"spend_logs_metadata": {"caller_agent": "litellm-metadata"}},
    }

    await _log_fallback(fallback_logger, event, kwargs)

    assert _only_sample_labels(metric_name)["metadata_caller_agent"] == "litellm-metadata"


@pytest.mark.parametrize(("event", "metric_name"), _FALLBACK_EVENTS)
@pytest.mark.asyncio
async def test_fallback_metrics_do_not_mutate_the_request_metadata(
    fallback_logger: PrometheusLogger, event: _FallbackEvent, metric_name: str
):
    spend_logs_metadata: Final = {"caller_agent": "triage", "org": {"unit": "search"}}
    metadata: Final = {"requester_metadata": {"owner": "requester"}, "spend_logs_metadata": spend_logs_metadata}

    await _log_fallback(fallback_logger, event, {"model": "model-b", "metadata": metadata})

    assert _only_sample_labels(metric_name)["metadata_caller_agent"] == "triage"
    assert metadata == {
        "requester_metadata": {"owner": "requester"},
        "spend_logs_metadata": {"caller_agent": "triage", "org": {"unit": "search"}},
    }


@pytest.mark.parametrize(("event", "metric_name"), _FALLBACK_EVENTS)
@pytest.mark.asyncio
async def test_fallback_metrics_without_custom_metadata_labels_emit_no_metadata_labels(
    monkeypatch: pytest.MonkeyPatch, event: _FallbackEvent, metric_name: str
):
    monkeypatch.setattr(litellm, "custom_prometheus_metadata_labels", [])
    monkeypatch.setattr(litellm, "custom_prometheus_tags", [])
    _clear_prometheus_registry()
    try:
        logger: Final = PrometheusLogger()
        await _log_fallback(logger, event, {"model": "model-b", "metadata": {"spend_logs_metadata": {"x": "y"}}})

        labels: Final = _only_sample_labels(metric_name)
    finally:
        _clear_prometheus_registry()

    assert not any(name.startswith("metadata_") for name in labels)
    assert labels["fallback_model"] == "model-b"


_AUTO_ROUTED_LABELS: Final = (
    "routing_decision.tier",
    "routing_decision.cause",
    "routing_decision.routed_model",
    "nested.caller",
)
_LABEL_NAMES: Final = tuple(label.replace(".", "_") for label in _AUTO_ROUTED_LABELS)
_SUCCESS_REQUEST_METRICS: Final = (
    "litellm_proxy_total_requests_metric_total",
    "litellm_requests_metric_total",
    "litellm_spend_metric_total",
    "litellm_total_tokens_metric_total",
    "litellm_request_total_latency_metric_count",
    "litellm_llm_api_latency_metric_count",
    "litellm_deployment_total_requests_total",
    "litellm_deployment_success_responses_total",
)
_FAILURE_EVENT_METRICS: Final = (
    "litellm_llm_api_failed_requests_metric_total",
    "litellm_deployment_failure_responses_total",
    "litellm_deployment_total_requests_total",
)
_FAILURE_HOOK_METRICS: Final = (
    "litellm_proxy_failed_requests_metric_total",
    "litellm_proxy_total_requests_metric_total",
)


def _custom_labels_of(metric_name: str) -> list[tuple[str, ...]]:
    return [tuple(sample.labels[name] for name in _LABEL_NAMES) for sample in _metric_samples(metric_name)]


def _complexity_router_deployment(name: str, target: str) -> dict[str, object]:
    return {
        "model_name": name,
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {
                "tiers": {tier: target for tier in ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")}
            },
        },
    }


@pytest.fixture
def auto_routed_logger(monkeypatch: pytest.MonkeyPatch) -> Iterator[PrometheusLogger]:
    monkeypatch.setattr(litellm, "custom_prometheus_metadata_labels", list(_AUTO_ROUTED_LABELS))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    _clear_prometheus_registry()
    logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    yield logger
    _clear_prometheus_registry()


@pytest.fixture
def auto_router(auto_routed_logger: PrometheusLogger) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "tier-up",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "unused", "mock_response": "hello"},
            },
            {
                "model_name": "tier-down",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_key": "unused",
                    "mock_response": "litellm.InternalServerError",
                },
            },
            _complexity_router_deployment("smart-router", "tier-up"),
            _complexity_router_deployment("smart-router-down", "tier-down"),
        ],
        num_retries=0,
    )


LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS: Final = LOGGING_WORKER_MAX_TIME_PER_COROUTINE + 5.0


async def _call(
    router: litellm.Router,
    model: str,
    key_metadata: Mapping[str, object] | None = None,
    **spend_logs_metadata: object,
) -> None:
    with contextlib.suppress(litellm.InternalServerError):
        await router.acompletion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            metadata={"spend_logs_metadata": spend_logs_metadata, "user_api_key_auth_metadata": key_metadata},
        )
    await drain_logging_tasks()
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)


@pytest.mark.parametrize(
    ("model", "metric_names", "expected"),
    [
        pytest.param(
            "smart-router",
            _SUCCESS_REQUEST_METRICS,
            ("SIMPLE", "heuristic_scorer", "tier-up", "from-header"),
            id="auto-routed success",
        ),
        pytest.param(
            "tier-up", _SUCCESS_REQUEST_METRICS, ("None", "None", "None", "from-header"), id="direct success"
        ),
        pytest.param(
            "smart-router-down",
            _FAILURE_EVENT_METRICS,
            ("SIMPLE", "heuristic_scorer", "tier-down", "from-header"),
            id="auto-routed failure",
        ),
        pytest.param(
            "tier-down", _FAILURE_EVENT_METRICS, ("None", "None", "None", "from-header"), id="direct failure"
        ),
    ],
)
@pytest.mark.asyncio
async def test_request_metrics_carry_the_routing_decision_of_an_auto_routed_call(
    auto_router: litellm.Router, model: str, metric_names: tuple[str, ...], expected: tuple[str, ...]
):
    await _call(auto_router, model, nested={"caller": "from-header"}, routing_decision={"tier": "CALLER"})

    assert {name: _custom_labels_of(name) for name in metric_names} == {name: [expected] for name in metric_names}


_KEY_GAUGES: Final = ("litellm_remaining_api_key_requests_for_model", "litellm_remaining_api_key_tokens_for_model")
_KEY_METADATA_LABELS: Final = ("KEY-META", "None", "None", "from-header")


@pytest.mark.parametrize(
    ("model", "metric_names", "request_labels"),
    [
        pytest.param(
            "smart-router",
            _SUCCESS_REQUEST_METRICS,
            ("SIMPLE", "heuristic_scorer", "tier-up", "from-header"),
            id="auto-routed success",
        ),
        pytest.param("tier-up", _SUCCESS_REQUEST_METRICS, _KEY_METADATA_LABELS, id="direct success"),
        pytest.param("tier-down", _FAILURE_EVENT_METRICS, _KEY_METADATA_LABELS, id="direct failure"),
    ],
)
@pytest.mark.asyncio
async def test_key_metadata_labels_what_the_router_did_not_route_and_the_key_gauges(
    auto_router: litellm.Router, model: str, metric_names: tuple[str, ...], request_labels: tuple[str, ...]
):
    await _call(
        auto_router,
        model,
        key_metadata={"routing_decision": {"tier": "KEY-META"}},
        nested={"caller": "from-header"},
        routing_decision={"tier": "CALLER"},
    )

    gauges: Final = _KEY_GAUGES if metric_names is _SUCCESS_REQUEST_METRICS else ()
    assert {name: _custom_labels_of(name) for name in (*metric_names, *gauges)} == {
        **{name: [request_labels] for name in metric_names},
        **{name: [_KEY_METADATA_LABELS] for name in gauges},
    }


class _SuccessRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[dict[str, object], object, object, object]] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.events.append((kwargs, response_obj, start_time, end_time))


_PROVIDER_HEADERS: Final = {"x_ratelimit_remaining_requests": 99, "x_ratelimit_remaining_tokens": 9999}
_V3_LIMITER_HEADERS: Final = {"x-ratelimit-api_key-limit-requests": 100, "x-ratelimit-api_key-remaining-requests": 99}
_ROUTER_REMAINING_LIMITS: Final = {"x-ratelimit-remaining-requests": 9, "x-ratelimit-remaining-tokens": 75}
_REMAINING_GAUGES: Final = ("litellm_remaining_requests_metric", "litellm_remaining_tokens_metric")
_V3_GAUGES: Final = ("litellm_api_key_rate_limit_allowed_metric", "litellm_api_key_rate_limit_used_metric")


class _RouterWithRemainingLimits:
    def __init__(self, remaining: Mapping[str, int]) -> None:
        self.remaining = remaining

    def health(self) -> "_RouterWithRemainingLimits":
        return self

    async def usage(self, model_group: str, kind: str) -> Mapping[str, int]:
        return self.remaining


@pytest.mark.parametrize(
    ("logged_headers", "router_remaining", "gauges"),
    [
        pytest.param(_PROVIDER_HEADERS, {}, _REMAINING_GAUGES, id="provider headers"),
        pytest.param(_V3_LIMITER_HEADERS, {}, _V3_GAUGES, id="v3 limiter headers"),
        pytest.param({}, _ROUTER_REMAINING_LIMITS, _REMAINING_GAUGES, id="router remaining limits"),
    ],
)
@pytest.mark.parametrize(
    ("key_metadata", "gauge_labels"),
    [
        pytest.param({"routing_decision": {"tier": "KEY-META"}}, _KEY_METADATA_LABELS, id="key metadata"),
        pytest.param(None, ("None", "None", "None", "from-header"), id="no key metadata"),
    ],
)
@pytest.mark.asyncio
async def test_rate_limit_gauges_of_an_auto_routed_call_never_take_its_tier(
    auto_routed_logger: PrometheusLogger,
    auto_router: litellm.Router,
    monkeypatch: pytest.MonkeyPatch,
    logged_headers: Mapping[str, int],
    router_remaining: Mapping[str, int],
    gauges: tuple[str, ...],
    key_metadata: Mapping[str, object] | None,
    gauge_labels: tuple[str, ...],
):
    recorder: Final = _SuccessRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    await _call(auto_router, "smart-router", key_metadata=key_metadata, nested={"caller": "from-header"})
    kwargs, response_obj, start_time, end_time = recorder.events[0]
    payload: Final = kwargs["standard_logging_object"]
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _RouterWithRemainingLimits(router_remaining))

    await auto_routed_logger.async_log_success_event(
        kwargs={
            **kwargs,
            "standard_logging_object": {
                **payload,
                "hidden_params": {**payload["hidden_params"], "additional_headers": dict(logged_headers)},
            },
        },
        response_obj=response_obj,
        start_time=start_time,
        end_time=end_time,
    )

    assert _custom_labels_of("litellm_requests_metric_total") == [
        ("SIMPLE", "heuristic_scorer", "tier-up", "from-header")
    ]
    assert {name: _custom_labels_of(name) for name in gauges} == {name: [gauge_labels] for name in gauges}


@pytest.mark.parametrize(
    ("request_data", "expected"),
    [
        pytest.param(
            {
                "standard_logging_object": {
                    "metadata": {
                        "routing_decision": {
                            "tier": "SIMPLE",
                            "cause": "heuristic_scorer",
                            "routed_model": "tier-down",
                        },
                        "spend_logs_metadata": {"nested": {"caller": "from-header"}},
                    }
                }
            },
            ("SIMPLE", "heuristic_scorer", "tier-down", "from-header"),
            id="logged payload",
        ),
        pytest.param(
            {
                key: {
                    "routing_decision": {"tier": "CALLER"},
                    "nested": {"caller": "body"},
                    "spend_logs_metadata": {"nested": {"caller": "body"}},
                }
                for key in ("metadata", "litellm_metadata")
            },
            ("None", "None", "None", "None"),
            id="caller body without a logged payload",
        ),
        pytest.param({"standard_logging_object": None}, ("None", "None", "None", "None"), id="null payload"),
        pytest.param({}, ("None", "None", "None", "None"), id="no payload"),
    ],
)
@pytest.mark.asyncio
async def test_proxy_failure_metrics_take_custom_labels_only_from_the_logged_payload(
    auto_routed_logger: PrometheusLogger, request_data: dict[str, object], expected: tuple[str, ...]
):
    await auto_routed_logger.async_post_call_failure_hook(
        request_data={"model": "smart-router", **request_data},
        original_exception=litellm.InternalServerError("boom", llm_provider="openai", model="smart-router"),
        user_api_key_dict=UserAPIKeyAuth(token="test-token"),
    )

    assert {name: _custom_labels_of(name) for name in _FAILURE_HOOK_METRICS} == {
        name: [expected] for name in _FAILURE_HOOK_METRICS
    }


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        pytest.param(401, ("None", "expired-alias"), id="401"),
        pytest.param(429, ("bad-key-hash", "expired-alias"), id="429"),
    ],
)
@pytest.mark.asyncio
async def test_proxy_failure_metrics_never_label_a_401_with_the_key_hash(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected: tuple[str, str]
):
    monkeypatch.setattr(
        litellm, "custom_prometheus_metadata_labels", ["user_api_key_hash", "metadata.user_api_key_alias"]
    )
    _clear_prometheus_registry()
    await PrometheusLogger().async_post_call_failure_hook(
        request_data={
            "model": "smart-router",
            "standard_logging_object": {
                "metadata": {"user_api_key_hash": "bad-key-hash", "user_api_key_alias": "expired-alias"}
            },
        },
        original_exception=HTTPException(status_code=status_code, detail="refused"),
        user_api_key_dict=UserAPIKeyAuth(token="test-token"),
    )

    assert {
        name: [
            (sample.labels["user_api_key_hash"], sample.labels["metadata_user_api_key_alias"])
            for sample in _metric_samples(name)
        ]
        for name in _FAILURE_HOOK_METRICS
    } == {name: [expected] for name in _FAILURE_HOOK_METRICS}
    _clear_prometheus_registry()


_COOLDOWN_LABELS: Final = {
    "litellm_model_name": "gpt-4o-mini",
    "model_id": "model-123",
    "api_base": "https://api.openai.com",
    "api_provider": "openai",
    "exception_status": "429",
}


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        pytest.param({}, _COOLDOWN_LABELS, id="no-custom-labels"),
        pytest.param(
            {"custom_prometheus_metadata_labels": ["metadata.department"]},
            {**_COOLDOWN_LABELS, "metadata_department": "None"},
            id="metadata",
        ),
        pytest.param(
            {"custom_prometheus_tags": ["prod"]}, {**_COOLDOWN_LABELS, "tag_prod": "false"}, id="tags"
        ),
        pytest.param(
            {"custom_prometheus_metadata_labels": ["metadata.department"], "custom_prometheus_tags": ["prod"]},
            {**_COOLDOWN_LABELS, "metadata_department": "None", "tag_prod": "false"},
            id="metadata-and-tags",
        ),
        pytest.param(
            {"custom_prometheus_metadata_labels": ["metadata.department"], "prometheus_exclude_labels": ["api_base"]},
            {
                "litellm_model_name": "gpt-4o-mini",
                "model_id": "model-123",
                "api_provider": "openai",
                "exception_status": "429",
                "metadata_department": "None",
            },
            id="exclude-filter",
        ),
        pytest.param(
            {
                "custom_prometheus_metadata_labels": ["metadata.department"],
                "prometheus_metrics_config": [
                    {
                        "group": "cooldown",
                        "metrics": ["litellm_deployment_cooled_down"],
                        "include_labels": ["model_id", "exception_status"],
                    }
                ],
            },
            {"model_id": "model-123", "exception_status": "429"},
            id="include-filter",
        ),
    ],
)
def test_deployment_cooled_down_emits_every_declared_label(
    monkeypatch: pytest.MonkeyPatch, settings: Mapping[str, object], expected: Mapping[str, str]
):
    for name in ("custom_prometheus_metadata_labels", "custom_prometheus_tags"):
        monkeypatch.setattr(litellm, name, [])
    for name in ("prometheus_exclude_labels", "prometheus_metrics_config"):
        monkeypatch.setattr(litellm, name, None)
    for name, value in settings.items():
        monkeypatch.setattr(litellm, name, value)
    _clear_prometheus_registry()
    try:
        PrometheusLogger().increment_deployment_cooled_down(**_COOLDOWN_LABELS)

        labels: Final = _only_sample_labels("litellm_deployment_cooled_down_total")
    finally:
        _clear_prometheus_registry()

    assert labels == expected


_PROJECT_LABEL_VALUES: Final = ("proj-id", "proj-alias")
_LOGGED_PROJECT_LABEL_VALUES: Final = ("other-id", "other-alias")
_NO_PROJECT_LABEL_VALUES: Final = ("None", "None")
_PROJECT_METADATA: Final = {"user_api_key_project_id": "other-id", "user_api_key_project_alias": "other-alias"}
_DEPLOYMENT_FAILURE_METRICS: Final = (
    "litellm_deployment_failure_responses_total",
    "litellm_deployment_total_requests_total",
)


@pytest.fixture
def project_labeled_logger(monkeypatch: pytest.MonkeyPatch) -> Iterator[PrometheusLogger]:
    monkeypatch.setattr(litellm, "custom_prometheus_metadata_labels", ["project_id", "project_alias"])
    _clear_prometheus_registry()
    yield PrometheusLogger()
    _clear_prometheus_registry()


def _project_labels_of(metric_name: str) -> list[tuple[str, str]]:
    return [(sample.labels["project_id"], sample.labels["project_alias"]) for sample in _metric_samples(metric_name)]


def _project_key() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(token="test-token", project_id="proj-id", project_alias="proj-alias")


@pytest.fixture(params=(True, False), ids=("authenticated", "refused before authorization finished"))
def request_is_authenticated(request: pytest.FixtureRequest) -> Iterator[bool]:
    authenticated: Final = request.param is True
    token: Final = REQUEST_AUTH.set(_project_key() if authenticated else None)
    try:
        yield authenticated
    finally:
        REQUEST_AUTH.reset(token)


@pytest.mark.parametrize(
    "original_exception",
    [
        pytest.param(HTTPException(status_code=429, detail="project rpm exceeded"), id="litellm-limiter-429"),
        pytest.param(
            litellm.RateLimitError("upstream 429", llm_provider="openai", model="gpt-4o-mini"), id="provider-429"
        ),
    ],
)
@pytest.mark.parametrize(
    "request_data",
    [
        pytest.param({"standard_logging_object": {"metadata": dict(_PROJECT_METADATA)}}, id="logged payload"),
        pytest.param({}, id="no logged payload"),
        pytest.param({"no-log": True}, id="no-log"),
    ],
)
@pytest.mark.asyncio
async def test_proxy_failure_metrics_label_a_bare_project_alias_from_the_key(
    project_labeled_logger: PrometheusLogger, request_data: dict[str, object], original_exception: Exception
):
    await project_labeled_logger.async_post_call_failure_hook(
        request_data={"model": "gpt-4o-mini", **request_data},
        original_exception=original_exception,
        user_api_key_dict=_project_key(),
    )

    assert {name: _project_labels_of(name) for name in _FAILURE_HOOK_METRICS} == {
        name: [_PROJECT_LABEL_VALUES] for name in _FAILURE_HOOK_METRICS
    }


@pytest.mark.parametrize(
    ("logged_metadata", "params_metadata", "labels_when_refused"),
    [
        pytest.param(_PROJECT_METADATA, {}, _LOGGED_PROJECT_LABEL_VALUES, id="logged payload"),
        pytest.param({}, _PROJECT_METADATA, _NO_PROJECT_LABEL_VALUES, id="litellm_params metadata"),
        pytest.param(
            {},
            {"user_api_key_auth": UserAPIKeyAuth(project_id="other-id")},
            _NO_PROJECT_LABEL_VALUES,
            id="key auth object",
        ),
    ],
)
def test_deployment_failure_metrics_label_a_bare_project_alias(
    project_labeled_logger: PrometheusLogger,
    request_is_authenticated: bool,
    logged_metadata: Mapping[str, object],
    params_metadata: Mapping[str, object],
    labels_when_refused: tuple[str, str],
):
    project_labeled_logger.set_llm_deployment_failure_metrics(
        {
            "model": "gpt-4o-mini",
            "exception": litellm.RateLimitError("upstream 429", llm_provider="openai", model="gpt-4o-mini"),
            "standard_logging_object": {"model_id": "model-123", "metadata": dict(logged_metadata)},
            "litellm_params": {"metadata": dict(params_metadata)},
        }
    )

    expected: Final = _PROJECT_LABEL_VALUES if request_is_authenticated else labels_when_refused
    assert {name: _project_labels_of(name) for name in _DEPLOYMENT_FAILURE_METRICS} == {
        name: [expected] for name in _DEPLOYMENT_FAILURE_METRICS
    }


@pytest.mark.asyncio
async def test_llm_api_failure_metric_labels_a_bare_project_alias(
    project_labeled_logger: PrometheusLogger, request_is_authenticated: bool
):
    logged: Final = _standard_logging_payload_with_requester_metadata()

    await project_labeled_logger.async_log_failure_event(
        kwargs={
            "model": "gpt-4o-mini",
            "litellm_params": {"metadata": {}},
            "standard_logging_object": {**logged, "metadata": {**logged["metadata"], **_PROJECT_METADATA}},
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert _project_labels_of("litellm_llm_api_failed_requests_metric_total") == [
        _PROJECT_LABEL_VALUES if request_is_authenticated else _LOGGED_PROJECT_LABEL_VALUES
    ]


@pytest.mark.parametrize(("event", "metric_name"), _FALLBACK_EVENTS)
@pytest.mark.asyncio
async def test_fallback_metrics_label_a_bare_project_alias(
    project_labeled_logger: PrometheusLogger,
    request_is_authenticated: bool,
    event: _FallbackEvent,
    metric_name: str,
):
    await _log_fallback(project_labeled_logger, event, {"model": "model-b", "metadata": dict(_PROJECT_METADATA)})

    assert _project_labels_of(metric_name) == [
        _PROJECT_LABEL_VALUES if request_is_authenticated else _NO_PROJECT_LABEL_VALUES
    ]
