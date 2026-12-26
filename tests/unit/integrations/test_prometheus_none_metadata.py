"""
Unit tests for Prometheus handling of None metadata in litellm_params.

When the Responses API sends streaming requests, litellm_params.metadata
can be None, causing AttributeError: 'NoneType' object has no attribute 'get'
in set_llm_deployment_success_metrics.
"""

from datetime import datetime
from typing import Final

import pytest
from prometheus_client import REGISTRY


from litellm.integrations.prometheus import PrometheusLogger
from litellm.types.integrations.prometheus import UserAPIKeyLabelValues
from litellm.types.interactions.generated import InteractionsAPIResponse


@pytest.fixture(scope="function")
def prometheus_logger():
    """Create a PrometheusLogger instance for testing."""
    collectors = list(REGISTRY._collector_to_names.keys())
    for collector in collectors:
        REGISTRY.unregister(collector)
    return PrometheusLogger()


def _samples(metric_name: str) -> tuple[tuple[str, float], ...]:
    return tuple(
        (sample.labels["model_id"], sample.value)
        for metric in REGISTRY.collect()
        for sample in metric.samples  # comprehension-ok: prometheus nests samples under metrics
        if sample.name == metric_name
    )


@pytest.mark.parametrize(
    "litellm_params, model_id",
    [
        pytest.param({"litellm_params": {"metadata": None, "custom_llm_provider": "openai"}}, "", id="none metadata"),
        pytest.param({}, "", id="no litellm_params"),
        pytest.param(
            {
                "litellm_params": {
                    "metadata": None,
                    "litellm_metadata": {"model_info": {"id": "test-model-id"}},
                    "custom_llm_provider": "openai",
                }
            },
            "test-model-id",
            id="litellm_metadata",
        ),
    ],
)
def test_deployment_success_is_recorded_without_request_metadata(
    prometheus_logger: PrometheusLogger, litellm_params: dict[str, object], model_id: str
) -> None:
    """The Responses API streams with litellm_params["metadata"] = None. The metric writer logs and drops every
    exception, so only the recorded samples show whether it got through."""
    prometheus_logger.set_llm_deployment_success_metrics(
        request_kwargs={
            **litellm_params,
            "model": "gpt-4o",
            "standard_logging_object": {
                "api_base": "https://api.openai.com",
                "hidden_params": {"additional_headers": None, "litellm_overhead_time_ms": None},
                "metadata": {
                    "user_api_key_hash": "test-key",
                    "user_api_key_alias": None,
                    "user_api_key_team_id": None,
                    "user_api_key_team_alias": None,
                },
                "model": "gpt-4o",
                "response_cost": 0.001,
            },
        },
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1, 0, 0, 1),
        enum_values=UserAPIKeyLabelValues(hashed_api_key="test-key", requested_model="gpt-4o"),
        output_tokens=10.0,
    )

    assert _samples("litellm_deployment_state") == ((model_id, 0.0),)
    assert [
        sample.value
        for sample in prometheus_logger.litellm_deployment_success_responses.collect()[0].samples
        if sample.name == "litellm_deployment_success_responses_total"
    ] == [1.0]


def _requests_recorded() -> float:
    family: Final = next((f for f in REGISTRY.collect() if f.name == "litellm_requests_metric"), None)
    return sum(s.value for s in family.samples if s.name.endswith("_total")) if family is not None else 0.0


@pytest.mark.parametrize(
    "call_type",
    [
        "aget_interaction",
        "adelete_interaction",
        "avideo_content",
        "adelete_responses",
        "acreate_realtime_client_secret",
        "acreate_realtime_transcription_session",
        "arealtime_calls",
        "acreate_realtime_translation_client_secret",
        "arealtime_translation_calls",
    ],
)
async def test_a_success_event_without_a_logging_payload_is_skipped(
    prometheus_logger: PrometheusLogger, call_type: str
):
    before: Final = _requests_recorded()

    await prometheus_logger.async_log_success_event(
        kwargs={
            "model": "gemini-3-flash",
            "call_type": call_type,
            "litellm_params": {},
            "standard_logging_object": None,
        },
        response_obj=None,
        start_time=datetime.now(),
        end_time=datetime.now(),
    )

    assert _requests_recorded() == before


@pytest.mark.parametrize("status", ["in_progress", "queued", "failed", "cancelled", "incomplete", "budget_exceeded"])
async def test_an_interaction_create_that_produced_no_output_is_skipped_without_usage(
    prometheus_logger: PrometheusLogger, status: str
):
    before: Final = _requests_recorded()

    await prometheus_logger.async_log_success_event(
        kwargs={
            "model": "gemini-3-flash",
            "call_type": "acreate_interaction",
            "litellm_params": {},
            "standard_logging_object": None,
        },
        response_obj=InteractionsAPIResponse(id="interaction-1", status=status),
        start_time=datetime.now(),
        end_time=datetime.now(),
    )

    assert _requests_recorded() == before


@pytest.mark.parametrize(
    ("call_type", "response_obj"),
    [
        ("acompletion", None),
        ("acreate_interaction", InteractionsAPIResponse(id="interaction-1", status="completed")),
        ("acreate_interaction", InteractionsAPIResponse(id="interaction-1", status="requires_action")),
        ("acreate_interaction", InteractionsAPIResponse(id="interaction-1", status="requires_continuation")),
        (
            "acreate_interaction",
            InteractionsAPIResponse(id="interaction-1", status="completed", usage={"total_tokens": 12}),
        ),
    ],
)
async def test_a_billable_success_event_without_a_logging_payload_still_fails(
    prometheus_logger: PrometheusLogger, call_type: str, response_obj: object
):
    with pytest.raises(ValueError, match="standard_logging_object is required"):
        await prometheus_logger.async_log_success_event(
            kwargs={
                "model": "gemini-3-flash",
                "call_type": call_type,
                "litellm_params": {},
                "standard_logging_object": None,
            },
            response_obj=response_obj,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )
