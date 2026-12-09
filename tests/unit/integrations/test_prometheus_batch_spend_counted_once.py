import datetime
from collections.abc import Iterator
from itertools import chain
from typing import Final

import pytest
from prometheus_client import REGISTRY
from prometheus_client.samples import Sample

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.integrations.prometheus import PrometheusLogger
from litellm.proxy import proxy_server
from litellm.types.utils import LiteLLMBatch
from litellm.types.videos.utils import POLLED_VIDEO_STATUS_KWARG

BATCH_COST: Final = 0.42


def _clear_prometheus_registry() -> None:
    for collector in list(REGISTRY._collector_to_names.keys()):
        try:
            REGISTRY.unregister(collector)
        except Exception:
            pass


def _spend_samples() -> Iterator[Sample]:
    return chain.from_iterable(metric.samples for metric in REGISTRY.collect())


def _spend_counted() -> float:
    return sum(sample.value for sample in _spend_samples() if sample.name == "litellm_spend_metric_total")


def _payload(call_type: str) -> dict[str, object]:
    return {
        "id": "t",
        "call_type": call_type,
        "response_cost": BATCH_COST,
        "status": "success",
        "total_tokens": 30,
        "prompt_tokens": 20,
        "completion_tokens": 10,
        "startTime": 1.0,
        "endTime": 2.0,
        "completionStartTime": 1.5,
        "model": "gemini-2.5-flash",
        "model_id": None,
        "model_group": None,
        "api_base": "",
        "custom_llm_provider": "vertex_ai",
        "request_tags": [],
        "end_user": None,
        "cache_hit": False,
        "stream": False,
        "response": {},
        "model_parameters": {},
        "metadata": {
            "user_api_key_hash": "h",
            "user_api_key_alias": "a",
            "user_api_key_team_id": "t",
            "user_api_key_team_alias": "ta",
            "user_api_key_user_id": "u",
            "user_api_key_user_email": "e@x.com",
            "user_api_key_org_id": None,
            "user_api_key_org_alias": None,
            "requester_metadata": None,
            "user_api_key_end_user_id": None,
            "usage_object": None,
        },
        "hidden_params": {"litellm_overhead_time_ms": None, "additional_headers": None},
    }


def _batch(batch_id: str, status: str = "completed") -> LiteLLMBatch:
    return LiteLLMBatch(
        id=batch_id,
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-in",
        object="batch",
        status=status,
        output_file_id="file-out" if status == "completed" else None,
    )


async def _log_retrieve(
    logger: PrometheusLogger,
    response_obj: object,
    call_type: str = "aretrieve_batch",
    polled_video_id: str | None = None,
) -> None:
    now: Final = datetime.datetime(2026, 1, 1)
    await logger.async_log_success_event(
        kwargs={
            "model": "gemini-2.5-flash",
            "call_type": call_type,
            "response_cost": BATCH_COST,
            "litellm_params": {"metadata": {}, "video_id": polled_video_id},
            "standard_logging_object": _payload(call_type),
            POLLED_VIDEO_STATUS_KWARG: "completed" if polled_video_id else None,
        },
        response_obj=response_obj,
        start_time=now,
        end_time=now,
    )


@pytest.fixture
def prometheus_logger(monkeypatch: pytest.MonkeyPatch) -> PrometheusLogger:
    _clear_prometheus_registry()
    monkeypatch.setattr(proxy_server.proxy_logging_obj.internal_usage_cache, "dual_cache", DualCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    return PrometheusLogger()


@pytest.mark.asyncio
async def test_repeat_retrieves_of_a_finished_batch_count_its_cost_once(prometheus_logger: PrometheusLogger):
    for _ in range(5):
        await _log_retrieve(prometheus_logger, _batch("batch-1"))

    assert _spend_counted() == pytest.approx(BATCH_COST)


@pytest.mark.asyncio
async def test_each_finished_batch_counts_its_own_cost(prometheus_logger: PrometheusLogger):
    await _log_retrieve(prometheus_logger, _batch("batch-1"))
    await _log_retrieve(prometheus_logger, _batch("batch-2"))
    await _log_retrieve(prometheus_logger, _batch("batch-1"))

    assert _spend_counted() == pytest.approx(2 * BATCH_COST)


@pytest.mark.asyncio
async def test_repeat_status_polls_of_a_finished_video_count_its_cost_once(prometheus_logger: PrometheusLogger):
    for _ in range(3):
        await _log_retrieve(prometheus_logger, None, call_type="avideo_status", polled_video_id="video-1")

    assert _spend_counted() == pytest.approx(BATCH_COST)


@pytest.mark.asyncio
async def test_requests_that_are_not_job_polls_count_their_cost_every_time(prometheus_logger: PrometheusLogger):
    for _ in range(3):
        await _log_retrieve(prometheus_logger, litellm.ModelResponse(), call_type="acompletion")

    assert _spend_counted() == pytest.approx(3 * BATCH_COST)
