from datetime import datetime, timezone

import pytest
from prometheus_client import REGISTRY

from litellm.integrations.prometheus import PrometheusLogger
from litellm.types.guardrails import GuardrailEventHooks
from tests.unit.integrations.prometheus_rust_support import (
    enable_rust_prometheus,
    rust_success,
    series,
    standard_payload,
)


@pytest.fixture(autouse=True)
def rust_prometheus(monkeypatch):
    enable_rust_prometheus(monkeypatch)


@pytest.fixture(autouse=True)
def cleanup_prometheus_registry():
    for collector in list(REGISTRY._collector_to_names.keys()):
        REGISTRY.unregister(collector)
    yield
    for collector in list(REGISTRY._collector_to_names.keys()):
        REGISTRY.unregister(collector)


METRIC = "litellm_overhead_with_guardrails_latency_metric"


RECEIVED_AT_PROXY = {"litellm_received_at": datetime(2026, 1, 1, tzinfo=timezone.utc)}
PRE_AND_POST_CALL_GUARDRAILS = [
    {"guardrail_mode": GuardrailEventHooks.pre_call, "duration": 0.2},
    {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.1},
]
OVERLAPPING_PRE_CALL_GUARDRAILS = [
    {"guardrail_mode": GuardrailEventHooks.pre_call, "start_time": 10.0, "end_time": 10.2, "duration": 0.2},
    {"guardrail_mode": GuardrailEventHooks.pre_call, "start_time": 10.05, "end_time": 10.2, "duration": 0.15},
]
BOTH_MODES = [GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call]


async def _observed(
    hidden_params: dict | None = None,
    metadata: dict | None = None,
    metric: str = METRIC,
    api_call_start_time: datetime | None = None,
    **fields: object,
) -> list[float]:
    logger = PrometheusLogger()
    now = datetime.now()
    payload = standard_payload(
        hidden_params={"additional_headers": None} | (hidden_params or {}),
        **fields,
    )
    kwargs = {
        "model": "gpt-4o",
        "litellm_params": {"metadata": metadata or {}},
        "start_time": now,
        "end_time": now,
        "standard_logging_object": payload,
        "api_call_start_time": api_call_start_time,
    }
    await rust_success(logger, kwargs, None)
    return [value for _, value in series(metric)]


def _guardrail_seconds(observed: list[float]) -> float:
    assert len(observed) <= 1
    return observed[0] if observed else 0.0


@pytest.mark.asyncio
async def test_get_guardrail_overhead_seconds_sums_pre_post_excludes_during():
    observed = await _observed(
        guardrail_information=[
            {"guardrail_mode": GuardrailEventHooks.pre_call, "duration": 0.1},
            {"guardrail_mode": GuardrailEventHooks.during_call, "duration": 0.5},
            {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.25},
            {"guardrail_mode": GuardrailEventHooks.post_call},
        ],
    )
    assert abs(_guardrail_seconds(observed) - 0.35) < 1e-6


@pytest.mark.asyncio
async def test_get_guardrail_overhead_seconds_no_guardrails_is_zero():
    assert _guardrail_seconds(await _observed(model="gpt-4o")) == 0.0


@pytest.mark.asyncio
async def test_get_guardrail_overhead_seconds_accepts_plain_string_mode():
    observed = await _observed(
        guardrail_information=[
            {"guardrail_mode": "pre_call", "duration": 0.2},
            {"guardrail_mode": "during_call", "duration": 0.9},
        ],
    )
    assert abs(_guardrail_seconds(observed) - 0.2) < 1e-6


@pytest.mark.asyncio
async def test_get_guardrail_overhead_seconds_excludes_list_mode_with_during_call():
    observed = await _observed(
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
    assert abs(_guardrail_seconds(observed) - 0.05) < 1e-6


@pytest.mark.asyncio
async def test_get_guardrail_overhead_seconds_counts_pure_pre_post_list_mode():
    observed = await _observed(
        guardrail_information=[
            {"guardrail_mode": [GuardrailEventHooks.pre_call], "duration": 0.1},
            {"guardrail_mode": ["post_call"], "duration": 0.2},
        ],
    )
    assert abs(_guardrail_seconds(observed) - 0.3) < 1e-6


@pytest.mark.asyncio
async def test_get_guardrail_overhead_seconds_excludes_logging_only_and_mcp():
    observed = await _observed(
        guardrail_information=[
            {"guardrail_mode": GuardrailEventHooks.logging_only, "duration": 0.4},
            {"guardrail_mode": GuardrailEventHooks.pre_mcp_call, "duration": 0.3},
            {"guardrail_mode": GuardrailEventHooks.during_mcp_call, "duration": 0.2},
            {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.05},
        ],
    )
    assert abs(_guardrail_seconds(observed) - 0.05) < 1e-6


@pytest.mark.asyncio
async def test_get_guardrail_overhead_seconds_ignores_dict_mode_without_error():
    observed = await _observed(
        guardrail_information=[
            {"guardrail_mode": {"tags": {"default": ["pre_call"]}}, "duration": 0.3},
            {"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.05},
        ],
    )
    assert abs(_guardrail_seconds(observed) - 0.05) < 1e-6


@pytest.mark.asyncio
async def test_get_guardrail_overhead_seconds_ignores_dict_inside_list_mode():
    observed = await _observed(
        guardrail_information=[
            {"guardrail_mode": [GuardrailEventHooks.pre_call, {"k": "v"}], "duration": 0.1},
        ],
    )
    assert abs(_guardrail_seconds(observed) - 0.1) < 1e-6


@pytest.mark.asyncio
async def test_get_guardrail_overhead_seconds_handles_single_dict_payload():
    observed = await _observed(
        guardrail_information={
            "guardrail_mode": "logging_only",
            "duration": 0.7,
            "guardrail_name": "xecguard",
        },
    )
    assert _guardrail_seconds(observed) == 0.0


@pytest.mark.asyncio
async def test_get_guardrail_overhead_seconds_counts_single_pre_call_dict():
    observed = await _observed(
        guardrail_information={"guardrail_mode": "pre_call", "duration": 0.3},
    )
    assert abs(_guardrail_seconds(observed) - 0.3) < 1e-6


@pytest.mark.asyncio
async def test_overhead_with_guardrails_recorded_when_only_guardrails_no_sdk_overhead():
    observed = await _observed(
        hidden_params={},
        guardrail_information=[{"guardrail_mode": GuardrailEventHooks.post_call, "duration": 0.2}],
    )

    assert len(observed) == 1
    assert abs(observed[0] - 0.2) < 1e-6


@pytest.mark.asyncio
async def test_overhead_with_guardrails_recorded_when_sdk_overhead_is_zero():
    observed = await _observed(
        hidden_params={"litellm_overhead_time_ms": 0.0},
        guardrail_information=[{"guardrail_mode": GuardrailEventHooks.pre_call, "duration": 0.1}],
    )

    assert abs(observed[0] - 0.1) < 1e-6


@pytest.mark.asyncio
async def test_overhead_with_guardrails_skipped_when_no_overhead_and_no_guardrails():
    observed = await _observed(hidden_params={})

    assert observed == []


def test_overhead_with_guardrails_metric_is_registered():
    PrometheusLogger()

    registered = [family.name for family in REGISTRY.collect() if family.name == METRIC]
    assert registered, "litellm_overhead_with_guardrails_latency_metric not registered"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hidden_params", "metadata", "expected_seconds"),
    [
        pytest.param(
            {"litellm_overhead_time_ms": 300.0},
            RECEIVED_AT_PROXY,
            0.4,
            id="receive_anchored_overhead_spans_pre_call",
        ),
        pytest.param({"litellm_overhead_time_ms": 100.0}, {}, 0.4, id="sdk_anchored_overhead_adds_pre_call"),
        pytest.param({}, RECEIVED_AT_PROXY, 0.3, id="no_overhead_keeps_pre_call"),
    ],
)
async def test_overhead_with_guardrails_counts_pre_call_guardrail_time_once(hidden_params, metadata, expected_seconds):
    observed = await _observed(hidden_params, metadata, guardrail_information=PRE_AND_POST_CALL_GUARDRAILS)
    assert observed == [pytest.approx(expected_seconds)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "overhead_ms", "guardrail_information", "expected_seconds"),
    [
        pytest.param(
            RECEIVED_AT_PROXY,
            300.0,
            PRE_AND_POST_CALL_GUARDRAILS,
            0.1,
            id="proxy_request_drops_pre_call_guardrail_time",
        ),
        pytest.param({}, 300.0, PRE_AND_POST_CALL_GUARDRAILS, 0.3, id="sdk_overhead_never_spanned_the_guardrail"),
        pytest.param(
            RECEIVED_AT_PROXY,
            300.0,
            OVERLAPPING_PRE_CALL_GUARDRAILS,
            0.1,
            id="parallel_guardrails_count_their_overlap_once",
        ),
        pytest.param(
            RECEIVED_AT_PROXY,
            150.0,
            PRE_AND_POST_CALL_GUARDRAILS,
            0.0,
            id="guardrail_longer_than_overhead_stops_at_zero",
        ),
        pytest.param(
            RECEIVED_AT_PROXY, -50.0, PRE_AND_POST_CALL_GUARDRAILS, -0.05, id="negative_overhead_is_left_as_is"
        ),
    ],
)
async def test_overhead_metric_excludes_pre_call_guardrail_time(
    metadata, overhead_ms, guardrail_information, expected_seconds
):
    observed = await _observed(
        {"litellm_overhead_time_ms": overhead_ms},
        metadata,
        metric="litellm_overhead_latency_metric",
        guardrail_information=guardrail_information,
    )
    assert observed == [pytest.approx(expected_seconds)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("llm_call_started_at", "expected_seconds"),
    [
        pytest.param(1000.5, 0.4, id="start_time_splits_pre_and_post_runs"),
        pytest.param(None, 0.6, id="unknown_llm_call_start_keeps_both_runs"),
    ],
)
async def test_guardrail_configured_for_both_modes_keeps_its_post_call_time(llm_call_started_at, expected_seconds):
    observed = await _observed(
        {"litellm_overhead_time_ms": 300.0},
        RECEIVED_AT_PROXY,
        api_call_start_time=None
        if llm_call_started_at is None
        else datetime.fromtimestamp(llm_call_started_at, tz=timezone.utc),
        guardrail_information=[
            {"guardrail_mode": BOTH_MODES, "duration": 0.2, "start_time": 1000.0},
            {"guardrail_mode": BOTH_MODES, "duration": 0.1, "start_time": 1001.0},
        ],
    )
    assert observed == [pytest.approx(expected_seconds)]
