from datetime import datetime
from typing import Final

import pytest
from prometheus_client import REGISTRY

from litellm.integrations.prometheus import PrometheusLogger
from litellm.types.interactions.generated import InteractionsAPIResponse
from tests.unit.integrations.prometheus_rust_support import enable_rust_prometheus, rust_success, series


@pytest.fixture(autouse=True)
def rust_prometheus(monkeypatch):
    enable_rust_prometheus(monkeypatch)


@pytest.fixture(scope="function")
def prometheus_logger():
    collectors = list(REGISTRY._collector_to_names.keys())
    for collector in collectors:
        REGISTRY.unregister(collector)
    return PrometheusLogger()


def _standard_logging_object() -> dict[str, object]:
    return {
        "id": "none-metadata",
        "call_type": "completion",
        "status": "success",
        "api_base": "https://api.openai.com",
        "hidden_params": {
            "additional_headers": None,
            "litellm_overhead_time_ms": None,
        },
        "metadata": {
            "user_api_key_hash": "test-key",
            "user_api_key_alias": None,
            "user_api_key_team_id": None,
            "user_api_key_team_alias": None,
            "user_api_key_user_id": None,
            "user_api_key_user_email": None,
            "user_api_key_org_id": None,
            "user_api_key_org_alias": None,
            "user_api_key_end_user_id": None,
            "requester_metadata": None,
            "usage_object": None,
        },
        "model": "gpt-4o",
        "model_group": "gpt-4o",
        "model_id": None,
        "custom_llm_provider": "openai",
        "response_cost": 0.001,
        "prompt_tokens": 5,
        "completion_tokens": 10,
        "total_tokens": 15,
        "request_tags": [],
        "end_user": None,
        "cache_hit": False,
        "stream": False,
        "model_parameters": {},
        "startTime": 1.0,
        "endTime": 2.0,
        "completionStartTime": 2.0,
        "response": {"id": "chatcmpl-1"},
    }


def _request_kwargs(litellm_params: dict[str, object] | None) -> dict[str, object]:
    now: Final = datetime.now()
    kwargs: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "standard_logging_object": _standard_logging_object(),
        "start_time": now,
        "end_time": now,
    }
    if litellm_params is not None:
        kwargs["litellm_params"] = litellm_params
    return kwargs


def _deployment_success_labelsets() -> list[dict[str, str]]:
    return [labels for labels, value in series("litellm_deployment_success_responses_total") if value == 1.0]


class TestNoneMetadataHandling:
    @pytest.mark.asyncio
    async def test_set_llm_deployment_success_metrics_with_none_metadata(self, prometheus_logger):
        request_kwargs = _request_kwargs({"metadata": None, "custom_llm_provider": "openai"})

        await rust_success(prometheus_logger, request_kwargs, None)

        assert len(_deployment_success_labelsets()) == 1

    @pytest.mark.asyncio
    async def test_set_llm_deployment_success_metrics_with_missing_litellm_params(self, prometheus_logger):
        request_kwargs = _request_kwargs(None)

        await rust_success(prometheus_logger, request_kwargs, None)

        assert len(_deployment_success_labelsets()) == 1

    @pytest.mark.asyncio
    async def test_set_llm_deployment_success_metrics_with_litellm_metadata_key(self, prometheus_logger):
        request_kwargs = _request_kwargs(
            {
                "metadata": None,
                "litellm_metadata": {"model_info": {"id": "test-model-id"}},
                "custom_llm_provider": "openai",
            }
        )

        await rust_success(prometheus_logger, request_kwargs, None)

        assert len(_deployment_success_labelsets()) == 1
        assert [labels["model_id"] for labels, _ in series("litellm_deployment_state")] == ["test-model-id"]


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
