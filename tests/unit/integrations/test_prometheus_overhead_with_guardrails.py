"""
Unit tests for litellm_overhead_with_guardrails_latency_metric.

The metric reports total internal latency LiteLLM adds around the provider
call = SDK overhead (litellm_overhead_time_ms) + pre/post-call guardrail
durations. During-call (moderation) guardrails run concurrently with the LLM
call and are excluded so they don't inflate the overhead.
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from prometheus_client import REGISTRY

from litellm.integrations.prometheus import PrometheusLogger
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.integrations.prometheus import UserAPIKeyLabelValues
from litellm.types.utils import StandardLoggingPayload


@pytest.fixture(autouse=True)
def cleanup_prometheus_registry():
    """Clean up prometheus registry before/after each test."""
    for collector in list(REGISTRY._collector_to_names.keys()):
        REGISTRY.unregister(collector)
    yield
    for collector in list(REGISTRY._collector_to_names.keys()):
        REGISTRY.unregister(collector)


def test_get_guardrail_overhead_seconds_sums_pre_post_excludes_during():
    """Helper sums pre/post durations, excludes during_call, tolerates missing values."""
    payload = StandardLoggingPayload(
        guardrail_information=[
            {"guardrail_mode": GuardrailEventHooks.pre_call, "duration": 0.1},
            {"guardrail_mode": GuardrailEventHooks.during_call, "duration": 0.5},
            {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.25},
            {"guardrail_mode": GuardrailEventHooks.post_call},  # no duration -> 0
        ],
    )
    # 0.1 (pre) + 0.25 (post) = 0.35; during_call 0.5 excluded; missing duration -> 0
    assert abs(PrometheusLogger._get_guardrail_overhead_seconds(payload) - 0.35) < 1e-6


def test_get_guardrail_overhead_seconds_counts_a_concurrent_replayed_reasoning_scan_once():
    payload = StandardLoggingPayload(
        guardrail_information=[
            {"guardrail_name": "presidio", "guardrail_mode": "pre_call", "duration": 0.2},
            {
                "guardrail_name": "presidio",
                "guardrail_mode": "pre_call",
                "duration": 0.3,
                "guardrail_scope": "replayed_reasoning",
            },
            {"guardrail_name": "keywords", "guardrail_mode": "pre_call", "duration": 0.1},
        ],
    )

    assert PrometheusLogger._get_guardrail_overhead_seconds(payload) == pytest.approx(0.4)


def test_get_guardrail_overhead_seconds_no_guardrails_is_zero():
    """No guardrail_information at all -> 0.0."""
    assert (
        PrometheusLogger._get_guardrail_overhead_seconds(
            StandardLoggingPayload(model="gpt-4o")
        )
        == 0.0
    )


def test_get_guardrail_overhead_seconds_accepts_plain_string_mode():
    """guardrail_mode may arrive as a plain string after serialization."""
    payload = StandardLoggingPayload(
        guardrail_information=[
            {"guardrail_mode": "pre_call", "duration": 0.2},
            {"guardrail_mode": "during_call", "duration": 0.9},
        ],
    )
    # only pre_call counts; during_call excluded
    assert abs(PrometheusLogger._get_guardrail_overhead_seconds(payload) - 0.2) < 1e-6


def test_get_guardrail_overhead_seconds_excludes_list_mode_with_during_call():
    """A list-typed guardrail_mode containing during_call must be excluded.

    guardrail_mode is typed Optional[Union[GuardrailEventHooks,
    List[GuardrailEventHooks], GuardrailMode]]; a list mixing in during_call is
    not additive (concurrent) overhead and must not be counted.
    """
    payload = StandardLoggingPayload(
        guardrail_information=[
            {
                "guardrail_mode": [
                    GuardrailEventHooks.pre_call,
                    GuardrailEventHooks.during_call,
                ],
                "duration": 0.3,
            },
            {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.05},
        ],
    )
    # the list entry mixes in during_call -> excluded; only the post_call counts
    assert abs(PrometheusLogger._get_guardrail_overhead_seconds(payload) - 0.05) < 1e-6


def test_get_guardrail_overhead_seconds_counts_pure_pre_post_list_mode():
    """A list-typed mode containing only additive (pre/post) phases is counted."""
    payload = StandardLoggingPayload(
        guardrail_information=[
            {"guardrail_mode": [GuardrailEventHooks.pre_call], "duration": 0.1},
            {"guardrail_mode": ["post_call"], "duration": 0.2},
        ],
    )
    assert abs(PrometheusLogger._get_guardrail_overhead_seconds(payload) - 0.3) < 1e-6


def test_get_guardrail_overhead_seconds_excludes_logging_only_and_mcp():
    """logging_only and MCP-specific modes do not block the response -> excluded."""
    payload = StandardLoggingPayload(
        guardrail_information=[
            {"guardrail_mode": GuardrailEventHooks.logging_only, "duration": 0.4},
            {"guardrail_mode": GuardrailEventHooks.pre_mcp_call, "duration": 0.3},
            {"guardrail_mode": GuardrailEventHooks.during_mcp_call, "duration": 0.2},
            {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.05},
        ],
    )
    # only the post_call guardrail is additive, user-visible overhead
    assert abs(PrometheusLogger._get_guardrail_overhead_seconds(payload) - 0.05) < 1e-6


def test_get_guardrail_overhead_seconds_ignores_dict_mode_without_error():
    """guardrail_mode may be a GuardrailMode TypedDict (an unhashable dict at
    runtime, from the enterprise Mode-hook path). It must not raise TypeError and
    must not be counted (the phase can't be resolved to a blocking pre/post)."""
    payload = StandardLoggingPayload(
        guardrail_information=[
            # GuardrailMode TypedDict -> plain dict at runtime
            {"guardrail_mode": {"tags": {"default": ["pre_call"]}}, "duration": 0.3},
            {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.05},
        ],
    )
    # dict-typed mode is ignored (no TypeError); only the post_call entry counts
    assert abs(PrometheusLogger._get_guardrail_overhead_seconds(payload) - 0.05) < 1e-6


def test_get_guardrail_overhead_seconds_ignores_dict_inside_list_mode():
    """A list-typed mode containing a dict must not raise and the dict is ignored."""
    payload = StandardLoggingPayload(
        guardrail_information=[
            {"guardrail_mode": [GuardrailEventHooks.pre_call, {"k": "v"}], "duration": 0.1},
        ],
    )
    # the dict is ignored; remaining mode is pre_call -> counted
    assert abs(PrometheusLogger._get_guardrail_overhead_seconds(payload) - 0.1) < 1e-6


def test_get_guardrail_overhead_seconds_handles_single_dict_payload():
    """guardrail_information may be a single dict (e.g. xecguard) rather than a
    list. Iterating it would yield string keys and crash the success-metrics
    block, so a lone dict must be evaluated as one entry, not raise."""
    payload = StandardLoggingPayload(
        guardrail_information={
            "guardrail_mode": "logging_only",
            "duration": 0.7,
            "guardrail_name": "xecguard",
        },
    )
    # the single dict is logging_only -> excluded, and must not raise
    assert PrometheusLogger._get_guardrail_overhead_seconds(payload) == 0.0


def test_get_guardrail_overhead_seconds_counts_single_pre_call_dict():
    """A single pre/post-call dict (not wrapped in a list) is still counted."""
    payload = StandardLoggingPayload(
        guardrail_information={"guardrail_mode": "pre_call", "duration": 0.3},
    )
    assert abs(PrometheusLogger._get_guardrail_overhead_seconds(payload) - 0.3) < 1e-6


def _patch_label_factory(monkeypatch):
    monkeypatch.setattr(
        "litellm.integrations.prometheus.prometheus_label_factory",
        lambda **kwargs: {},
    )


def test_overhead_with_guardrails_recorded_when_only_guardrails_no_sdk_overhead(monkeypatch):
    """Guardrail-only overhead is recorded even when SDK overhead is absent."""
    _patch_label_factory(monkeypatch)
    logger = PrometheusLogger()
    mock_metric = MagicMock()
    logger.litellm_overhead_with_guardrails_latency_metric = mock_metric

    payload = StandardLoggingPayload(
        hidden_params={},  # no litellm_overhead_time_ms
        guardrail_information=[
            {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.2}
        ],
    )
    logger._set_overhead_with_guardrails_metric(
        payload, enum_values=MagicMock(), label_context=MagicMock()
    )

    mock_metric.labels.return_value.observe.assert_called_once()
    observed = mock_metric.labels.return_value.observe.call_args[0][0]
    assert abs(observed - 0.2) < 1e-6


def test_overhead_with_guardrails_recorded_when_sdk_overhead_is_zero(monkeypatch):
    """SDK overhead of exactly 0 (walrus-falsy) must not suppress the metric."""
    _patch_label_factory(monkeypatch)
    logger = PrometheusLogger()
    mock_metric = MagicMock()
    logger.litellm_overhead_with_guardrails_latency_metric = mock_metric

    payload = StandardLoggingPayload(
        hidden_params={"litellm_overhead_time_ms": 0.0},
        guardrail_information=[
            {"guardrail_mode": GuardrailEventHooks.pre_call, "duration": 0.1}
        ],
    )
    logger._set_overhead_with_guardrails_metric(
        payload, enum_values=MagicMock(), label_context=MagicMock()
    )

    observed = mock_metric.labels.return_value.observe.call_args[0][0]
    assert abs(observed - 0.1) < 1e-6


@pytest.mark.parametrize(
    ("hidden_params", "overhead_starts_at_proxy_receive", "expected_seconds"),
    [
        pytest.param({"litellm_overhead_time_ms": 300.0}, True, 0.4, id="receive_anchored_overhead_spans_pre_call"),
        pytest.param({"litellm_overhead_time_ms": 100.0}, False, 0.4, id="sdk_anchored_overhead_adds_pre_call"),
        pytest.param({}, True, 0.3, id="no_overhead_keeps_pre_call"),
    ],
)
def test_overhead_with_guardrails_counts_pre_call_guardrail_time_once(
    monkeypatch, hidden_params, overhead_starts_at_proxy_receive, expected_seconds
):
    """A 200 ms pre_call guardrail inside a receive-anchored overhead is not added a second time."""
    _patch_label_factory(monkeypatch)
    logger = PrometheusLogger()
    mock_metric = MagicMock()
    logger.litellm_overhead_with_guardrails_latency_metric = mock_metric

    payload = StandardLoggingPayload(
        hidden_params=hidden_params,
        guardrail_information=[
            {"guardrail_mode": GuardrailEventHooks.pre_call, "duration": 0.2},
            {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.1},
        ],
    )
    logger._set_overhead_with_guardrails_metric(
        payload,
        enum_values=MagicMock(),
        label_context=MagicMock(),
        overhead_starts_at_proxy_receive=overhead_starts_at_proxy_receive,
    )

    observed = mock_metric.labels.return_value.observe.call_args[0][0]
    assert observed == pytest.approx(expected_seconds)


def test_success_metrics_count_pre_call_guardrail_once_for_a_proxy_request():
    """A request stamped with litellm_received_at reports overhead plus post_call time only."""
    logger = PrometheusLogger()
    request_kwargs = {
        "litellm_params": {
            "metadata": {"litellm_received_at": datetime(2026, 1, 1, tzinfo=timezone.utc)},
            "custom_llm_provider": "openai",
        },
        "model": "gpt-4o",
        "standard_logging_object": {
            "api_base": "https://api.openai.com",
            "hidden_params": {"additional_headers": None, "litellm_overhead_time_ms": 300.0},
            "metadata": {"user_api_key_hash": "test-key"},
            "model": "gpt-4o",
            "response_cost": 0.001,
            "guardrail_information": [
                {"guardrail_mode": GuardrailEventHooks.pre_call, "duration": 0.2},
                {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.1},
            ],
        },
    }

    logger.set_llm_deployment_success_metrics(
        request_kwargs=request_kwargs,
        start_time=datetime(2026, 1, 1, 0, 0, 0),
        end_time=datetime(2026, 1, 1, 0, 0, 1),
        enum_values=UserAPIKeyLabelValues(hashed_api_key="test-key", requested_model="gpt-4o"),
    )

    sums = [
        sample.value
        for metric in REGISTRY.collect()
        for sample in metric.samples
        if sample.name == "litellm_overhead_with_guardrails_latency_metric_sum"
    ]
    assert sums == [pytest.approx(0.4)]


_RECEIVED_AT_PROXY = {"litellm_received_at": datetime(2026, 1, 1, tzinfo=timezone.utc)}
_PRE_AND_POST_CALL_GUARDRAILS = [
    {"guardrail_mode": GuardrailEventHooks.pre_call, "duration": 0.2},
    {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.1},
]
_OVERLAPPING_PRE_CALL_GUARDRAILS = [
    {"guardrail_mode": GuardrailEventHooks.pre_call, "start_time": 10.0, "end_time": 10.2, "duration": 0.2},
    {"guardrail_mode": GuardrailEventHooks.pre_call, "start_time": 10.05, "end_time": 10.2, "duration": 0.15},
]


@pytest.mark.parametrize(
    ("metadata", "overhead_ms", "guardrail_information", "expected_seconds"),
    [
        pytest.param(
            _RECEIVED_AT_PROXY,
            300.0,
            _PRE_AND_POST_CALL_GUARDRAILS,
            0.1,
            id="proxy_request_drops_pre_call_guardrail_time",
        ),
        pytest.param({}, 300.0, _PRE_AND_POST_CALL_GUARDRAILS, 0.3, id="sdk_overhead_never_spanned_the_guardrail"),
        pytest.param(
            _RECEIVED_AT_PROXY,
            300.0,
            _OVERLAPPING_PRE_CALL_GUARDRAILS,
            0.1,
            id="parallel_guardrails_count_their_overlap_once",
        ),
        pytest.param(
            _RECEIVED_AT_PROXY,
            150.0,
            _PRE_AND_POST_CALL_GUARDRAILS,
            0.0,
            id="guardrail_longer_than_overhead_stops_at_zero",
        ),
        pytest.param(
            _RECEIVED_AT_PROXY, -50.0, _PRE_AND_POST_CALL_GUARDRAILS, -0.05, id="negative_overhead_is_left_as_is"
        ),
    ],
)
def test_overhead_metric_excludes_pre_call_guardrail_time(
    metadata, overhead_ms, guardrail_information, expected_seconds
):
    """Overhead measured from proxy receive time spans the pre_call guardrails, so their time is taken out."""
    logger = PrometheusLogger()
    request_kwargs = {
        "litellm_params": {"metadata": metadata, "custom_llm_provider": "openai"},
        "model": "gpt-4o",
        "standard_logging_object": {
            "api_base": "https://api.openai.com",
            "hidden_params": {"additional_headers": None, "litellm_overhead_time_ms": overhead_ms},
            "metadata": {"user_api_key_hash": "test-key"},
            "model": "gpt-4o",
            "response_cost": 0.001,
            "guardrail_information": guardrail_information,
        },
    }

    logger.set_llm_deployment_success_metrics(
        request_kwargs=request_kwargs,
        start_time=datetime(2026, 1, 1, 0, 0, 0),
        end_time=datetime(2026, 1, 1, 0, 0, 1),
        enum_values=UserAPIKeyLabelValues(hashed_api_key="test-key", requested_model="gpt-4o"),
    )

    sums = [
        sample.value
        for metric in REGISTRY.collect()
        for sample in metric.samples
        if sample.name == "litellm_overhead_latency_metric_sum"
    ]
    assert sums == [pytest.approx(expected_seconds)]


def test_overhead_with_guardrails_skipped_when_no_overhead_and_no_guardrails(monkeypatch):
    """Nothing to record -> the metric is not touched."""
    _patch_label_factory(monkeypatch)
    logger = PrometheusLogger()
    mock_metric = MagicMock()
    logger.litellm_overhead_with_guardrails_latency_metric = mock_metric

    payload = StandardLoggingPayload(hidden_params={})
    logger._set_overhead_with_guardrails_metric(
        payload, enum_values=MagicMock(), label_context=MagicMock()
    )

    mock_metric.labels.assert_not_called()


def test_overhead_with_guardrails_metric_is_registered():
    """The overhead-with-guardrails histogram is defined and registered on logger init."""
    logger = PrometheusLogger()
    assert logger.litellm_overhead_with_guardrails_latency_metric is not None

    registered = [
        name
        for name in REGISTRY._names_to_collectors
        if name.startswith("litellm_overhead_with_guardrails_latency_metric")
    ]
    assert registered, "litellm_overhead_with_guardrails_latency_metric not registered"


@pytest.mark.parametrize(
    ("llm_call_started_at", "expected_seconds"),
    [
        pytest.param(1000.5, 0.4, id="start_time_splits_pre_and_post_runs"),
        pytest.param(None, 0.6, id="unknown_llm_call_start_keeps_both_runs"),
    ],
)
def test_guardrail_configured_for_both_modes_keeps_its_post_call_time(
    monkeypatch, llm_call_started_at, expected_seconds
):
    """A guardrail with mode [pre_call, post_call] logs both modes on each run, so its start time tells them apart."""
    _patch_label_factory(monkeypatch)
    logger = PrometheusLogger()
    mock_metric = MagicMock()
    logger.litellm_overhead_with_guardrails_latency_metric = mock_metric
    both_modes = [GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call]

    payload = StandardLoggingPayload(
        hidden_params={"litellm_overhead_time_ms": 300.0},
        guardrail_information=[
            {"guardrail_mode": both_modes, "duration": 0.2, "start_time": 1000.0},
            {"guardrail_mode": both_modes, "duration": 0.1, "start_time": 1001.0},
        ],
    )
    logger._set_overhead_with_guardrails_metric(
        payload,
        enum_values=MagicMock(),
        label_context=MagicMock(),
        overhead_starts_at_proxy_receive=True,
        llm_call_started_at=llm_call_started_at,
    )

    observed = mock_metric.labels.return_value.observe.call_args[0][0]
    assert observed == pytest.approx(expected_seconds)
