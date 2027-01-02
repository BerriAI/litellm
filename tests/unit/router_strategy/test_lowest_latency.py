#### What this tests ####
#    Latency values recorded by lowest-latency routing must be JSON
#    serializable for non-chat responses too (embeddings/speech/image skip
#    the ModelResponse branch, so the raw timedelta used to leak into the
#    latency list and break the Redis cache sync). Issue #33169.

import asyncio
import copy
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import Mock

import httpx
import pytest
from fakeredis import FakeRedis as FakeSyncRedis
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis as FakeAsyncRedis
from pydantic import ValidationError

import litellm
from litellm.caching.caching import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.router import Router
from litellm.router_strategy.lowest_latency import LowestLatencyLoggingHandler, RoutingArgs
from litellm.types.llms.openai import HttpxBinaryResponseContent, ResponseAPIUsage, ResponsesAPIResponse

DEPLOYMENT_ID = "9876"
KWARGS = {
    "litellm_params": {
        "metadata": {
            "model_group": "gemini-embedding-001",
            "deployment": "vertex_ai/gemini-embedding-001",
        },
        "model_info": {"id": DEPLOYMENT_ID},
    }
}


def _embedding_response() -> litellm.EmbeddingResponse:
    return litellm.EmbeddingResponse(
        model="gemini-embedding-001",
        data=[{"embedding": [0.1, 0.2], "index": 0, "object": "embedding"}],
        object="list",
        usage=litellm.Usage(prompt_tokens=5, completion_tokens=0, total_tokens=5),
    )


def _recorded_latencies(cache: DualCache):
    cached = cache.get_cache(key="gemini-embedding-001_map") or {}
    return cached.get(DEPLOYMENT_ID, {}).get("latency_normalized", [])


def test_sync_embedding_latency_is_json_serializable():
    """log_success_event with datetime start/end (as the proxy passes) must not
    record a raw timedelta for non-ModelResponse results."""
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache)

    start_time = datetime(2026, 1, 1, 12, 0, 0)
    end_time = datetime(2026, 1, 1, 12, 0, 2)

    handler.log_success_event(
        response_obj=_embedding_response(),
        kwargs=KWARGS,
        start_time=start_time,
        end_time=end_time,
    )

    latencies = _recorded_latencies(cache)
    assert latencies, "expected a latency entry to be recorded"
    assert all(not isinstance(value, timedelta) for value in latencies), (
        f"raw timedelta leaked into latency list: {latencies}"
    )
    assert latencies[-1] == pytest.approx(2.0)
    # the exact failure mode from production: redis cache sync json.dumps
    json.dumps({"latency_normalized": latencies})


@pytest.mark.asyncio
async def test_async_embedding_latency_is_json_serializable():
    """async_log_success_event is the path the proxy actually hits."""
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache)

    start_time = datetime(2026, 1, 1, 12, 0, 0)
    end_time = datetime(2026, 1, 1, 12, 0, 3)

    await handler.async_log_success_event(
        response_obj=_embedding_response(),
        kwargs=KWARGS,
        start_time=start_time,
        end_time=end_time,
    )

    latencies = _recorded_latencies(cache)
    assert latencies, "expected a latency entry to be recorded"
    assert all(not isinstance(value, timedelta) for value in latencies), (
        f"raw timedelta leaked into latency list: {latencies}"
    )
    assert latencies[-1] == pytest.approx(3.0)
    json.dumps({"latency_normalized": latencies})


def _chat_response(completion_tokens: int) -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-4o-mini",
        choices=[
            litellm.Choices(
                finish_reason="stop",
                index=0,
                message=litellm.Message(content="hi", role="assistant"),
            )
        ],
        usage=litellm.Usage(
            prompt_tokens=10,
            completion_tokens=completion_tokens,
            total_tokens=10 + completion_tokens,
        ),
    )


_LOGGED_USAGE_OF_A_FAILED_ATTEMPT_READING_45_FROM_CACHE = {
    "metadata": {"usage_object": {"prompt_tokens_details": {"cached_tokens": 45}}}
}


def _chat_response_reading_30_of_50_tokens_from_cache() -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-4o-mini",
        choices=[litellm.Choices(finish_reason="stop", index=0, message=litellm.Message(content="hi"))],
        usage=litellm.Usage(
            prompt_tokens=45,
            completion_tokens=5,
            total_tokens=50,
            prompt_tokens_details={"cached_tokens": 30},
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("deployment_setting", "parallel_call_metadata", "minute_tokens"),
    [
        pytest.param({}, {}, 50, id="unset-counts-cache-reads"),
        pytest.param({"tpm_counts_cached_tokens": True}, {}, 50, id="true-counts-cache-reads"),
        pytest.param({"tpm_counts_cached_tokens": False}, {}, 20, id="false-leaves-cache-reads-out"),
        pytest.param(
            {},
            {"tpm_counts_cached_tokens": False, "model_info": {"id": "parallel", "tpm_counts_cached_tokens": False}},
            50,
            id="unset-counts-cache-reads-when-shared-metadata-names-a-parallel-deployment-that-excludes-them",
        ),
    ],
)
async def test_tpm_counts_cached_tokens_decides_whether_cache_reads_count_in_latency_routing_tpm(
    deployment_setting: dict[str, bool],
    parallel_call_metadata: dict[str, object],
    minute_tokens: int,
    use_async: bool,
):
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache)
    call_args = {
        "kwargs": {
            "standard_logging_object": _LOGGED_USAGE_OF_A_FAILED_ATTEMPT_READING_45_FROM_CACHE,
            "litellm_params": {
                **KWARGS["litellm_params"],
                "metadata": {**KWARGS["litellm_params"]["metadata"], **parallel_call_metadata},
                "model_info": {**KWARGS["litellm_params"]["model_info"], **deployment_setting},
            },
        },
        "response_obj": _chat_response_reading_30_of_50_tokens_from_cache(),
        "start_time": datetime(2026, 1, 1, 12, 0, 0),
        "end_time": datetime(2026, 1, 1, 12, 0, 2),
    }

    if use_async:
        await handler.async_log_success_event(**call_args)
    else:
        handler.log_success_event(**call_args)

    minutes = (cache.get_cache(key="gemini-embedding-001_map") or {})[DEPLOYMENT_ID]
    counted = [minute for name, minute in minutes.items() if name not in ("latency_normalized", "latency")]
    assert counted == [{"tpm": minute_tokens, "rpm": 1}], minutes


@pytest.mark.asyncio
async def test_async_chat_latency_normalized_per_token():
    """Chat responses go through the per-token normalization branch — with the
    up-front timedelta conversion the stored value must be seconds/token."""
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache)

    await handler.async_log_success_event(
        response_obj=_chat_response(completion_tokens=4),
        kwargs=KWARGS,
        start_time=datetime(2026, 1, 1, 12, 0, 0),
        end_time=datetime(2026, 1, 1, 12, 0, 2),
    )

    latencies = _recorded_latencies(cache)
    assert latencies and latencies[-1] == pytest.approx(0.5)  # 2s / 4 tokens
    json.dumps({"latency_normalized": latencies})


@pytest.mark.asyncio
async def test_async_chat_zero_completion_tokens_falls_back_to_seconds():
    """safe_divide_seconds returns None for zero tokens — the fallback branch
    must store plain float seconds, not a timedelta."""
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache)

    await handler.async_log_success_event(
        response_obj=_chat_response(completion_tokens=0),
        kwargs=KWARGS,
        start_time=datetime(2026, 1, 1, 12, 0, 0),
        end_time=datetime(2026, 1, 1, 12, 0, 3),
    )

    latencies = _recorded_latencies(cache)
    assert latencies and latencies[-1] == pytest.approx(3.0)
    assert not isinstance(latencies[-1], timedelta)
    json.dumps({"latency_normalized": latencies})


def test_sync_chat_zero_completion_tokens_falls_back_to_seconds():
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache)

    handler.log_success_event(
        response_obj=_chat_response(completion_tokens=0),
        kwargs=KWARGS,
        start_time=datetime(2026, 1, 1, 12, 0, 0),
        end_time=datetime(2026, 1, 1, 12, 0, 2),
    )

    latencies = _recorded_latencies(cache)
    assert latencies and latencies[-1] == pytest.approx(2.0)
    assert not isinstance(latencies[-1], timedelta)
    json.dumps({"latency_normalized": latencies})


MODEL_GROUP = "gpt-4o-mini"
FAST_TTFT_ID = "fast-ttft-short-output"
SLOW_TTFT_ID = "slow-ttft-long-output"
FAST_API_BASE = "https://fast.example.test/v1"
SLOW_API_BASE = "https://slow.example.test/v1"
STREAMING_DEPLOYMENTS = [
    {"model_info": {"id": FAST_TTFT_ID}, "litellm_params": {}},
    {"model_info": {"id": SLOW_TTFT_ID}, "litellm_params": {}},
]


def _streaming_kwargs(deployment_id: str, start_time: datetime, ttft_seconds: float):
    return {
        "litellm_params": {
            "metadata": {"model_group": MODEL_GROUP},
            "model_info": {"id": deployment_id},
        },
        "stream": True,
        "completion_start_time": start_time + timedelta(seconds=ttft_seconds),
    }


def _recorded_ttft(cache: DualCache, deployment_id: str):
    cached = cache.get_cache(key=f"{MODEL_GROUP}_map") or {}
    return cached.get(deployment_id, {}).get("time_to_first_token_seconds", [])


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_streaming_ttft_ranking_ignores_completion_length(sync_mode: bool):
    """Deployment A: TTFT 1s, 50 completion tokens. Deployment B: TTFT 3s, 500
    completion tokens. Dividing TTFT by completion tokens made B look faster
    (3/500 = 0.006 beats 1/50 = 0.02); actual TTFT must win."""
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache)
    start_time = datetime(2026, 1, 1, 12, 0, 0)
    end_time = start_time + timedelta(seconds=10)

    samples = (
        (FAST_TTFT_ID, 1.0, 50),
        (SLOW_TTFT_ID, 3.0, 500),
    )
    for deployment_id, ttft, completion_tokens in samples:
        kwargs = _streaming_kwargs(deployment_id, start_time, ttft)
        response_obj = _chat_response(completion_tokens=completion_tokens)
        if sync_mode:
            handler.log_success_event(
                response_obj=response_obj, kwargs=kwargs, start_time=start_time, end_time=end_time
            )
        else:
            await handler.async_log_success_event(
                response_obj=response_obj, kwargs=kwargs, start_time=start_time, end_time=end_time
            )

    assert _recorded_ttft(cache, FAST_TTFT_ID) == [pytest.approx(1.0)]
    assert _recorded_ttft(cache, SLOW_TTFT_ID) == [pytest.approx(3.0)]

    request_kwargs = {"stream": True, "metadata": {}}
    if sync_mode:
        picked = handler.get_available_deployments(
            model_group=MODEL_GROUP, healthy_deployments=STREAMING_DEPLOYMENTS, request_kwargs=request_kwargs
        )
    else:
        picked = await handler.async_get_available_deployments(
            model_group=MODEL_GROUP, healthy_deployments=STREAMING_DEPLOYMENTS, request_kwargs=request_kwargs
        )

    assert picked is not None
    assert picked["model_info"]["id"] == FAST_TTFT_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_ttft_window_keeps_newest_samples_when_full(sync_mode: bool):
    """Float timestamps, as the SDK passes them. Once max_latency_list_size
    samples exist the oldest TTFT is dropped so the window slides."""
    max_size = 3
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache, routing_args={"max_latency_list_size": max_size})
    start_time = 1_700_000_000.0
    ttfts = (0.1, 0.2, 0.3, 0.4)

    for ttft in ttfts:
        kwargs = {
            "litellm_params": {
                "metadata": {"model_group": MODEL_GROUP},
                "model_info": {"id": FAST_TTFT_ID},
            },
            "stream": True,
            "completion_start_time": start_time + ttft,
        }
        response_obj = _chat_response(completion_tokens=1)
        if sync_mode:
            handler.log_success_event(
                response_obj=response_obj, kwargs=kwargs, start_time=start_time, end_time=start_time + 1.0
            )
        else:
            await handler.async_log_success_event(
                response_obj=response_obj, kwargs=kwargs, start_time=start_time, end_time=start_time + 1.0
            )

    assert _recorded_ttft(cache, FAST_TTFT_ID) == [pytest.approx(ttft) for ttft in ttfts[-max_size:]]


@pytest.mark.asyncio
async def test_streaming_routing_ignores_per_token_ttft_samples_from_older_workers():
    """Workers on the previous release share the Redis map and keep writing
    seconds-per-token under the old "time_to_first_token" key during a rolling
    deploy. Those samples favor SLOW; routing must only read the seconds key."""
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache)
    cache.set_cache(
        key=f"{MODEL_GROUP}_map",
        value={
            FAST_TTFT_ID: {"time_to_first_token": [0.02], "time_to_first_token_seconds": [1.0]},
            SLOW_TTFT_ID: {"time_to_first_token": [0.006], "time_to_first_token_seconds": [3.0]},
        },
    )

    picked = await handler.async_get_available_deployments(
        model_group=MODEL_GROUP,
        healthy_deployments=STREAMING_DEPLOYMENTS,
        request_kwargs={"stream": True, "metadata": {}},
    )

    assert picked is not None
    assert picked["model_info"]["id"] == FAST_TTFT_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("ttft_percentile", "first_samples", "second_samples", "expected_id"),
    [
        (None, [0.1, 0.1, 1.0], [0.3, 0.3, 0.3], SLOW_TTFT_ID),
        (0.5, [0.1, 0.1, 1.0], [0.3, 0.3, 0.3], FAST_TTFT_ID),
        (0.9, [0.1, 0.1, 0.1, 0.1, 1.5], [0.3, 0.3, 0.3, 0.3, 0.3], SLOW_TTFT_ID),
    ],
    ids=["default_average", "p50", "p90"],
)
async def test_streaming_ttft_ranking_percentile(
    sync_mode: bool,
    ttft_percentile: float | None,
    first_samples: list[float],
    second_samples: list[float],
    expected_id: str,
):
    cache = DualCache()
    routing_args = {} if ttft_percentile is None else {"ttft_percentile": ttft_percentile}
    handler = LowestLatencyLoggingHandler(router_cache=cache, routing_args=routing_args)
    cache.set_cache(
        key=f"{MODEL_GROUP}_map",
        value={
            FAST_TTFT_ID: {"time_to_first_token_seconds": first_samples},
            SLOW_TTFT_ID: {"time_to_first_token_seconds": second_samples},
        },
    )

    if sync_mode:
        picked = handler.get_available_deployments(
            model_group=MODEL_GROUP,
            healthy_deployments=STREAMING_DEPLOYMENTS,
            request_kwargs={"stream": True, "metadata": {}},
        )
    else:
        picked = await handler.async_get_available_deployments(
            model_group=MODEL_GROUP,
            healthy_deployments=STREAMING_DEPLOYMENTS,
            request_kwargs={"stream": True, "metadata": {}},
        )

    assert picked is not None
    assert picked["model_info"]["id"] == expected_id


@pytest.mark.parametrize("ttft_percentile", [0, -0.1, 1.1])
def test_ttft_percentile_validation(ttft_percentile: float):
    with pytest.raises(ValidationError):
        RoutingArgs(ttft_percentile=ttft_percentile)


@pytest.mark.parametrize("ttft_percentile", [0.5, 0.9, 0.95, 1.0])
def test_ttft_percentile_accepts_valid_values(ttft_percentile: float):
    assert RoutingArgs(ttft_percentile=ttft_percentile).ttft_percentile == ttft_percentile


@pytest.mark.asyncio
async def test_ttft_percentile_does_not_change_non_streaming_routing():
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache, routing_args={"ttft_percentile": 0.9})
    cache.set_cache(
        key=f"{MODEL_GROUP}_map",
        value={
            FAST_TTFT_ID: {"latency_normalized": [1.0], "time_to_first_token_seconds": [0.1]},
            SLOW_TTFT_ID: {"latency_normalized": [0.2], "time_to_first_token_seconds": [1.5]},
        },
    )

    picked = await handler.async_get_available_deployments(
        model_group=MODEL_GROUP,
        healthy_deployments=STREAMING_DEPLOYMENTS,
        request_kwargs={"stream": False, "metadata": {}},
    )

    assert picked is not None
    assert picked["model_info"]["id"] == SLOW_TTFT_ID


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cached_entry",
    [{"latency_normalized": []}, {"2026-09-05-15-39": {"tpm": 28, "rpm": 1}}],
    ids=["empty_latency_list", "minute_bucket_only_as_cost_based_routing_writes"],
)
async def test_async_get_available_deployments_treats_missing_samples_as_zero_latency(cached_entry):
    cache = DualCache()
    handler = LowestLatencyLoggingHandler(router_cache=cache)
    cache.set_cache(
        key="gemini-embedding-001_map",
        value={DEPLOYMENT_ID: cached_entry, "slower": {"latency_normalized": [0.5]}},
    )
    healthy_deployments = [
        {"model_info": {"id": DEPLOYMENT_ID}, "litellm_params": {}},
        {"model_info": {"id": "slower"}, "litellm_params": {}},
    ]

    picked = await handler.async_get_available_deployments(
        model_group="gemini-embedding-001",
        healthy_deployments=healthy_deployments,
        request_kwargs={"stream": False, "metadata": {}},
    )

    assert picked is not None
    assert picked["model_info"]["id"] == DEPLOYMENT_ID


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ttft_samples", "expected_latency"),
    [([-602.0], 0.0), ([10.0, 10.0, -40.0], 10.0), ([float("nan"), 2.0], 2.0)],
    ids=["negative", "negative_average", "nan"],
)
async def test_unusable_ttft_samples_do_not_leave_the_buffer_window_empty(
    ttft_samples: list[float], expected_latency: float
):
    """``completion_start_time - start_time`` can be negative or NaN. With a non-zero
    ``lowest_latency_buffer`` a negative average pushes ``lowest_latency + buffer``
    below every candidate, so the group must still route instead of raising
    IndexError from ``random.choice``, and the bad samples must not reach the ranking."""
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache, routing_args={"lowest_latency_buffer": 5})
    cache.set_cache(
        key=f"{MODEL_GROUP}_map",
        value={FAST_TTFT_ID: {"time_to_first_token_seconds": ttft_samples}},
    )
    metadata: Final[dict[str, object]] = {}
    request_kwargs: Final[dict[str, object]] = {"stream": True, "metadata": metadata}

    picked = await handler.async_get_available_deployments(
        model_group=MODEL_GROUP,
        healthy_deployments=[{"model_info": {"id": FAST_TTFT_ID}, "litellm_params": {"api_base": FAST_API_BASE}}],
        request_kwargs=request_kwargs,
    )

    assert picked is not None
    assert picked["model_info"]["id"] == FAST_TTFT_ID
    assert metadata["_latency_per_deployment"] == {FAST_API_BASE: expected_latency}


@pytest.mark.asyncio
async def test_unusable_ttft_samples_fall_back_to_recorded_latency():
    """A deployment whose TTFT samples are all unusable is ranked by its recorded
    latency, so dirty samples cannot make it look like the fastest deployment."""
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache, routing_args={"lowest_latency_buffer": 5})
    cache.set_cache(
        key=f"{MODEL_GROUP}_map",
        value={
            FAST_TTFT_ID: {"latency_normalized": [0.1], "time_to_first_token_seconds": [-600.0]},
            SLOW_TTFT_ID: {"latency_normalized": [5.0], "time_to_first_token_seconds": [-300.0]},
        },
    )
    metadata: Final[dict[str, object]] = {}
    request_kwargs: Final[dict[str, object]] = {"stream": True, "metadata": metadata}

    picked = await handler.async_get_available_deployments(
        model_group=MODEL_GROUP,
        healthy_deployments=[
            {"model_info": {"id": FAST_TTFT_ID}, "litellm_params": {"api_base": FAST_API_BASE}},
            {"model_info": {"id": SLOW_TTFT_ID}, "litellm_params": {"api_base": SLOW_API_BASE}},
        ],
        request_kwargs=request_kwargs,
    )

    assert picked is not None
    assert picked["model_info"]["id"] == FAST_TTFT_ID
    assert metadata["_latency_per_deployment"] == {FAST_API_BASE: 0.1, SLOW_API_BASE: 5.0}


def _latency_router(routing_strategy_args: dict) -> Router:
    return Router(
        model_list=[
            {
                "model_name": MODEL_GROUP,
                "litellm_params": {"model": f"openai/{MODEL_GROUP}", "api_key": "sk-fake"},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in (FAST_TTFT_ID, SLOW_TTFT_ID)
        ],
        routing_strategy="latency-based-routing",
        routing_strategy_args=routing_strategy_args,
    )


def _seed_streaming_ttft(router: Router) -> None:
    router.cache.set_cache(
        key=f"{MODEL_GROUP}_map",
        value={
            FAST_TTFT_ID: {"time_to_first_token_seconds": [0.1, 0.1, 1.0]},
            SLOW_TTFT_ID: {"time_to_first_token_seconds": [0.3, 0.3, 0.3]},
        },
    )


async def _pick_streaming(router: Router) -> str:
    picked = await router.async_get_available_deployment(
        model=MODEL_GROUP,
        request_kwargs={"stream": True, "metadata": {}},
    )
    return picked["model_info"]["id"]


@pytest.mark.asyncio
async def test_runtime_routing_strategy_args_update_applies_ttft_percentile():
    """A config reload that adds ttft_percentile must reach the live selector,
    not sit unused until the proxy restarts."""
    router = _latency_router({"max_latency_list_size": 50})
    _seed_streaming_ttft(router)

    assert await _pick_streaming(router) == SLOW_TTFT_ID

    router.update_settings(routing_strategy_args={"max_latency_list_size": 50, "ttft_percentile": 0.5})

    assert await _pick_streaming(router) == FAST_TTFT_ID


@pytest.mark.asyncio
async def test_runtime_routing_strategy_args_update_keeps_previous_args_when_invalid():
    router = _latency_router({"ttft_percentile": 0.5})
    _seed_streaming_ttft(router)

    router.update_settings(routing_strategy_args={"ttft_percentile": 5})

    assert await _pick_streaming(router) == FAST_TTFT_ID


@pytest.mark.asyncio
async def test_runtime_routing_strategy_args_update_is_a_noop_without_a_selector():
    """simple-shuffle has no selector to re-link, so an args update must leave
    the router alone instead of blowing up on a missing selector attribute."""
    router = Router(
        model_list=[
            {
                "model_name": MODEL_GROUP,
                "litellm_params": {"model": f"openai/{MODEL_GROUP}", "api_key": "sk-fake"},
                "model_info": {"id": FAST_TTFT_ID},
            }
        ],
        routing_strategy="simple-shuffle",
    )

    router.update_settings(routing_strategy_args={"ttl": 5})

    assert router.routing_strategy_args == {"ttl": 5}
    assert await _pick_streaming(router) == FAST_TTFT_ID


FROZEN_NOW = datetime(2026, 1, 15, 12, 30, 15)
FROZEN_EPOCH = FROZEN_NOW.timestamp()


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return FROZEN_NOW if tz is None else FROZEN_NOW.astimezone(tz)


@pytest.fixture
def frozen_latency_clock(monkeypatch):
    monkeypatch.setattr("litellm.router_strategy.lowest_latency.datetime", _FrozenDatetime)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
@pytest.mark.usefixtures("frozen_latency_clock")
async def test_latency_memory_leak(sync_mode):
    """
    Test to make sure there's no memory leak caused by lowest latency routing

    - make 10 calls -> check memory
    - make 11th call -> no change in memory
    """
    test_cache = DualCache()
    lowest_latency_logger = LowestLatencyLoggingHandler(router_cache=test_cache)
    model_group = "gpt-3.5-turbo"
    deployment_id = "1234"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "gpt-3.5-turbo",
                "deployment": "azure/gpt-4.1-mini",
            },
            "model_info": {"id": deployment_id},
        }
    }
    start_time = FROZEN_EPOCH
    response_obj = {"usage": {"total_tokens": 50}}
    end_time = start_time + 5
    for _ in range(10):
        if sync_mode:
            lowest_latency_logger.log_success_event(
                response_obj=response_obj,
                kwargs=kwargs,
                start_time=start_time,
                end_time=end_time,
            )
        else:
            await lowest_latency_logger.async_log_success_event(
                response_obj=response_obj,
                kwargs=kwargs,
                start_time=start_time,
                end_time=end_time,
            )
    latency_key = f"{model_group}_map"
    cache_value = copy.deepcopy(test_cache.get_cache(key=latency_key))

    if sync_mode:
        lowest_latency_logger.log_success_event(
            response_obj=response_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )
    else:
        await lowest_latency_logger.async_log_success_event(
            response_obj=response_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )
    new_cache_value = test_cache.get_cache(key=latency_key)
    assert get_size(new_cache_value) <= get_size(cache_value), (
        f"Memory leak detected in function call! new_cache size={get_size(new_cache_value)}, old cache size={get_size(cache_value)}"
    )


def get_size(obj, seen=None):
    size = sys.getsizeof(obj)
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return 0
    seen.add(obj_id)
    if isinstance(obj, dict):
        size += sum([get_size(v, seen) for v in obj.values()])
        size += sum([get_size(k, seen) for k in obj.keys()])
    elif hasattr(obj, "__dict__"):
        size += get_size(obj.__dict__, seen)
    elif hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, bytearray)):
        size += sum([get_size(i, seen) for i in obj])
    return size


@pytest.mark.usefixtures("frozen_latency_clock")
def test_latency_updated():
    test_cache = DualCache()
    lowest_latency_logger = LowestLatencyLoggingHandler(router_cache=test_cache)
    model_group = "gpt-3.5-turbo"
    deployment_id = "1234"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "gpt-3.5-turbo",
                "deployment": "azure/gpt-4.1-mini",
            },
            "model_info": {"id": deployment_id},
        }
    }
    start_time = FROZEN_EPOCH
    response_obj = {"usage": {"total_tokens": 50}}
    end_time = start_time + 5
    lowest_latency_logger.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )
    latency_key = f"{model_group}_map"
    assert end_time - start_time == test_cache.get_cache(key=latency_key)[deployment_id]["latency_normalized"][0]


@pytest.mark.usefixtures("frozen_latency_clock")
def test_get_available_deployments():
    test_cache = DualCache()
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {"model": "azure/gpt-4.1-mini"},
            "model_info": {"id": "1234"},
        },
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {"model": "azure/gpt-4.1-mini"},
            "model_info": {"id": "5678"},
        },
    ]
    lowest_latency_logger = LowestLatencyLoggingHandler(router_cache=test_cache)
    model_group = "gpt-3.5-turbo"
    deployment_id = "1234"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "gpt-3.5-turbo",
                "deployment": "azure/gpt-4.1-mini",
            },
            "model_info": {"id": deployment_id},
        }
    }
    start_time = FROZEN_EPOCH
    response_obj = {"usage": {"total_tokens": 50}}
    end_time = start_time + 3
    lowest_latency_logger.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )
    deployment_id = "5678"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "gpt-3.5-turbo",
                "deployment": "azure/gpt-4.1-mini",
            },
            "model_info": {"id": deployment_id},
        }
    }
    start_time = FROZEN_EPOCH
    response_obj = {"usage": {"total_tokens": 20}}
    end_time = start_time + 2
    lowest_latency_logger.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )

    print(lowest_latency_logger.get_available_deployments(model_group=model_group, healthy_deployments=model_list))
    assert (
        lowest_latency_logger.get_available_deployments(model_group=model_group, healthy_deployments=model_list)[
            "model_info"
        ]["id"]
        == "5678"
    )


@pytest.mark.usefixtures("frozen_latency_clock")
def test_router_get_available_deployments():
    """
    Test if routers 'get_available_deployments' returns the fastest deployment
    """
    model_list = [
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-turbo",
                "api_key": "os.environ/AZURE_FRANCE_API_KEY",
                "api_base": "https://openai-france-1234.openai.azure.com",
                "rpm": 1440,
            },
            "model_info": {"id": 1},
        },
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-35-turbo",
                "api_key": "os.environ/AZURE_EUROPE_API_KEY",
                "api_base": "https://my-endpoint-europe-berri-992.openai.azure.com",
                "rpm": 6,
            },
            "model_info": {"id": 2},
        },
    ]
    router = Router(
        model_list=model_list,
        routing_strategy="latency-based-routing",
        set_verbose=False,
        num_retries=3,
    )

    deployment_id = 1
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "azure-model",
            },
            "model_info": {"id": 1},
        }
    }
    start_time = FROZEN_EPOCH
    response_obj = {"usage": {"total_tokens": 50}}
    end_time = start_time + 3
    router.lowestlatency_logger.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )
    deployment_id = 2
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "azure-model",
            },
            "model_info": {"id": 2},
        }
    }
    start_time = FROZEN_EPOCH
    response_obj = {"usage": {"total_tokens": 20}}
    end_time = start_time + 2
    router.lowestlatency_logger.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )

    print(router.get_available_deployment(model="azure-model"))
    assert router.get_available_deployment(model="azure-model")["model_info"]["id"] == "2"


@pytest.mark.parametrize("buffer", [0, 1])
@pytest.mark.asyncio
@pytest.mark.usefixtures("frozen_latency_clock")
async def test_lowest_latency_routing_buffer(buffer):
    """
    Allow shuffling calls within a certain latency buffer
    """
    model_list = [
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-turbo",
                "api_key": "os.environ/AZURE_FRANCE_API_KEY",
                "api_base": "https://openai-france-1234.openai.azure.com",
                "rpm": 1440,
            },
            "model_info": {"id": 1},
        },
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-35-turbo",
                "api_key": "os.environ/AZURE_EUROPE_API_KEY",
                "api_base": "https://my-endpoint-europe-berri-992.openai.azure.com",
                "rpm": 6,
            },
            "model_info": {"id": 2},
        },
    ]
    router = Router(
        model_list=model_list,
        routing_strategy="latency-based-routing",
        set_verbose=False,
        num_retries=3,
        routing_strategy_args={"lowest_latency_buffer": buffer},
    )

    deployment_id = 1
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "azure-model",
            },
            "model_info": {"id": 1},
        }
    }
    start_time = FROZEN_EPOCH
    response_obj = {"usage": {"total_tokens": 50}}
    end_time = start_time + 3
    router.lowestlatency_logger.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )
    deployment_id = 2
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "azure-model",
            },
            "model_info": {"id": 2},
        }
    }
    start_time = FROZEN_EPOCH
    response_obj = {"usage": {"total_tokens": 20}}
    end_time = start_time + 2
    router.lowestlatency_logger.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )

    selected_deployments = {}
    for _ in range(50):
        print(router.get_available_deployment(model="azure-model"))
        selected_deployments[router.get_available_deployment(model="azure-model")["model_info"]["id"]] = 1

    if buffer == 0:
        assert len(selected_deployments.keys()) == 1
    else:
        assert len(selected_deployments.keys()) == 2


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
@pytest.mark.usefixtures("frozen_latency_clock")
async def test_lowest_latency_routing_time_to_first_token(sync_mode):
    """
    If a deployment has
    - a fast time to first token
    - slow latency/output token

    test if:
    - for streaming, the deployment with fastest time to first token is picked
    - for non-streaming, fastest overall deployment is picked
    """
    model_list = [
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-turbo",
                "api_key": "os.environ/AZURE_FRANCE_API_KEY",
                "api_base": "https://openai-france-1234.openai.azure.com",
            },
            "model_info": {"id": 1},
        },
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-35-turbo",
                "api_key": "os.environ/AZURE_EUROPE_API_KEY",
                "api_base": "https://my-endpoint-europe-berri-992.openai.azure.com",
            },
            "model_info": {"id": 2},
        },
    ]
    router = Router(
        model_list=model_list,
        routing_strategy="latency-based-routing",
        set_verbose=False,
        num_retries=3,
    )
    deployment_id = 1
    start_time = FROZEN_NOW
    one_second_later = start_time + timedelta(seconds=1)

    three_seconds_later = start_time + timedelta(seconds=3)
    four_seconds_later = start_time + timedelta(seconds=4)

    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "azure-model",
            },
            "model_info": {"id": 1},
        },
        "stream": True,
        "completion_start_time": one_second_later,
    }

    response_obj = litellm.ModelResponse(usage=litellm.Usage(completion_tokens=50, total_tokens=50))
    end_time = four_seconds_later

    if sync_mode:
        router.lowestlatency_logger.log_success_event(
            response_obj=response_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )
    else:
        await router.lowestlatency_logger.async_log_success_event(
            response_obj=response_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )
    deployment_id = 2
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "azure-model",
            },
            "model_info": {"id": 2},
        },
        "stream": True,
        "completion_start_time": three_seconds_later,
    }
    response_obj = litellm.ModelResponse(usage=litellm.Usage(completion_tokens=50, total_tokens=50))
    end_time = three_seconds_later
    if sync_mode:
        router.lowestlatency_logger.log_success_event(
            response_obj=response_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )
    else:
        await router.lowestlatency_logger.async_log_success_event(
            response_obj=response_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )

    """
    TESTING

    - expect deployment 1 to be picked for streaming
    - expect deployment 2 to be picked for non-streaming
    """
    selected_deployments = {}
    for _ in range(3):
        print(router.get_available_deployment(model="azure-model"))
        selected_deployments[router.get_available_deployment(model="azure-model")["model_info"]["id"]] = 1

    assert len(selected_deployments.keys()) == 1
    assert "2" in list(selected_deployments.keys())

    selected_deployments = {}
    for _ in range(50):
        print(router.get_available_deployment(model="azure-model"))
        selected_deployments[
            router.get_available_deployment(model="azure-model", request_kwargs={"stream": True})["model_info"]["id"]
        ] = 1

    assert len(selected_deployments.keys()) == 1
    assert "1" in list(selected_deployments.keys())


@pytest.mark.usefixtures("frozen_latency_clock")
def test_latency_list_trimming_discards_oldest_entry():
    """
    When the latency list reaches max_latency_list_size, the oldest entry is
    discarded to make room for new entries. The newest entry is appended at
    the end of the list.
    """
    max_size = 3
    test_cache = DualCache()
    lowest_latency_logger = LowestLatencyLoggingHandler(
        router_cache=test_cache, routing_args={"max_latency_list_size": max_size}
    )

    model_group = "gpt-3.5-turbo"
    deployment_id = "test-deployment"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": model_group,
                "deployment": "azure/gpt-4.1-mini",
            },
            "model_info": {"id": deployment_id},
        }
    }

    latencies_to_add = []
    for i in range(max_size + 1):
        start_time = FROZEN_EPOCH
        response_obj = {"usage": {"total_tokens": 1, "completion_tokens": 1}}
        expected_latency = float(i + 1)
        end_time = start_time + expected_latency
        latencies_to_add.append(expected_latency)

        lowest_latency_logger.log_success_event(
            response_obj=response_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )

    latency_key = f"{model_group}_map"
    cached_data = test_cache.get_cache(key=latency_key)
    latency_list = cached_data[deployment_id]["latency_normalized"]

    assert len(latency_list) == max_size, f"Expected {max_size} entries, got {len(latency_list)}"

    newest_latency = latencies_to_add[-1]
    oldest_latency = latencies_to_add[0]
    tolerance = 0.1

    assert abs(latency_list[-1] - newest_latency) < tolerance, (
        f"Newest latency {newest_latency} should be at end, got {latency_list[-1]}"
    )

    for latency in latency_list:
        assert abs(latency - oldest_latency) > tolerance, (
            f"Oldest latency {oldest_latency} should have been discarded, found {latency}"
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("frozen_latency_clock")
async def test_latency_list_trimming_discards_oldest_entry_async():
    """
    Async counterpart: the oldest entry is discarded when the latency list is
    trimmed.
    """
    max_size = 3
    test_cache = DualCache()
    lowest_latency_logger = LowestLatencyLoggingHandler(
        router_cache=test_cache, routing_args={"max_latency_list_size": max_size}
    )

    model_group = "gpt-3.5-turbo"
    deployment_id = "test-deployment"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": model_group,
                "deployment": "azure/gpt-4.1-mini",
            },
            "model_info": {"id": deployment_id},
        }
    }

    latencies_to_add = []
    for i in range(max_size + 1):
        start_time = FROZEN_EPOCH
        response_obj = {"usage": {"total_tokens": 1, "completion_tokens": 1}}
        expected_latency = float(i + 1)
        end_time = start_time + expected_latency
        latencies_to_add.append(expected_latency)

        await lowest_latency_logger.async_log_success_event(
            response_obj=response_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )

    latency_key = f"{model_group}_map"
    cached_data = await test_cache.async_get_cache(key=latency_key)
    latency_list = cached_data[deployment_id]["latency_normalized"]

    assert len(latency_list) == max_size

    newest_latency = latencies_to_add[-1]
    oldest_latency = latencies_to_add[0]
    tolerance = 0.1

    assert abs(latency_list[-1] - newest_latency) < tolerance, (
        f"Newest latency {newest_latency} should be at end of list"
    )

    for latency in latency_list:
        assert abs(latency - oldest_latency) > tolerance, f"Oldest latency {oldest_latency} should have been discarded"


@pytest.mark.asyncio
@pytest.mark.usefixtures("frozen_latency_clock")
async def test_timeout_penalty_discards_oldest_entry():
    """
    Timeout penalties (1000.0) are appended to the latency list and, when the
    list is full, the oldest entry is discarded.
    """
    max_size = 3
    test_cache = DualCache()
    lowest_latency_logger = LowestLatencyLoggingHandler(
        router_cache=test_cache, routing_args={"max_latency_list_size": max_size}
    )

    model_group = "gpt-3.5-turbo"
    deployment_id = "test-deployment"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": model_group,
                "deployment": "azure/gpt-4.1-mini",
            },
            "model_info": {"id": deployment_id},
        }
    }

    for i in range(max_size):
        start_time = FROZEN_EPOCH
        response_obj = {"usage": {"total_tokens": 1, "completion_tokens": 1}}
        end_time = start_time + float(i + 1)

        await lowest_latency_logger.async_log_success_event(
            response_obj=response_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )

    timeout_kwargs = {
        **kwargs,
        "exception": litellm.Timeout(message="Request timed out", model="test-model", llm_provider="test"),
    }

    await lowest_latency_logger.async_log_failure_event(
        kwargs=timeout_kwargs,
        response_obj=None,
        start_time=FROZEN_EPOCH,
        end_time=FROZEN_EPOCH + 30,
    )

    latency_key = f"{model_group}_map"
    cached_data = await test_cache.async_get_cache(key=latency_key)
    latency_list = cached_data[deployment_id]["latency_normalized"]

    assert len(latency_list) == max_size

    assert latency_list[-1] == 1000.0, f"Timeout penalty should be at end of list, got {latency_list[-1]}"

    tolerance = 0.1
    for latency in latency_list[:-1]:
        assert abs(latency - 1.0) > tolerance, f"Oldest latency 1.0 should have been discarded, found {latency}"


@pytest.mark.usefixtures("frozen_latency_clock")
def test_list_order_preserved_after_multiple_trims():
    """
    After many trims, the list still holds the most recent `max_size` entries
    in insertion order (oldest at index 0, newest at index -1).
    """
    max_size = 3
    test_cache = DualCache()
    lowest_latency_logger = LowestLatencyLoggingHandler(
        router_cache=test_cache, routing_args={"max_latency_list_size": max_size}
    )

    model_group = "gpt-3.5-turbo"
    deployment_id = "test-deployment"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": model_group,
                "deployment": "azure/gpt-4.1-mini",
            },
            "model_info": {"id": deployment_id},
        }
    }

    all_latencies = []
    for i in range(10):
        start_time = FROZEN_EPOCH
        response_obj = {"usage": {"total_tokens": 1, "completion_tokens": 1}}
        expected_latency = float(i + 1)
        end_time = start_time + expected_latency
        all_latencies.append(expected_latency)

        lowest_latency_logger.log_success_event(
            response_obj=response_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )

    latency_key = f"{model_group}_map"
    cached_data = test_cache.get_cache(key=latency_key)
    latency_list = cached_data[deployment_id]["latency_normalized"]

    assert len(latency_list) == max_size

    expected_remaining = all_latencies[-max_size:]
    tolerance = 0.1

    for i, expected in enumerate(expected_remaining):
        assert abs(latency_list[i] - expected) < tolerance, f"At index {i}, expected ~{expected}, got {latency_list[i]}"


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
@pytest.mark.usefixtures("frozen_latency_clock")
async def test_usage_limits_filter_sync_and_async_logging(async_mode: bool) -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    model_group: Final = "usage-limits"
    deployments: Final = [
        {
            "model_name": model_group,
            "litellm_params": {"model": "openai/gpt-4o-mini", "rpm": 1},
            "model_info": {"id": "rpm-limited"},
        },
        {
            "model_name": model_group,
            "litellm_params": {"model": "openai/gpt-4o-mini", "tpm": 1},
            "model_info": {"id": "tpm-limited"},
        },
        {
            "model_name": model_group,
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "rpm": 3,
                "tpm": 1000,
            },
            "model_info": {"id": "available"},
        },
    ]
    response: Final = _chat_response(completion_tokens=4)

    log_kwargs: Final = tuple(
        {
            "litellm_params": {
                "metadata": {"model_group": model_group},
                "model_info": {"id": deployment_id},
            }
        }
        for deployment_id in ("rpm-limited", "tpm-limited")
    )
    for kwargs in log_kwargs:
        if async_mode:
            await handler.async_log_success_event(
                kwargs=kwargs,
                response_obj=response,
                start_time=FROZEN_EPOCH,
                end_time=FROZEN_EPOCH + 1,
            )
        else:
            handler.log_success_event(
                kwargs=kwargs,
                response_obj=response,
                start_time=FROZEN_EPOCH,
                end_time=FROZEN_EPOCH + 1,
            )

    selected: Final = (
        await handler.async_get_available_deployments(
            model_group=model_group,
            healthy_deployments=deployments,
            messages=[{"role": "user", "content": "check"}],
        )
        if async_mode
        else handler.get_available_deployments(
            model_group=model_group,
            healthy_deployments=deployments,
            messages=[{"role": "user", "content": "check"}],
        )
    )
    assert selected is not None
    assert selected["model_info"]["id"] == "available"

    blocked: Final = (
        await handler.async_get_available_deployments(
            model_group=model_group,
            healthy_deployments=deployments[:2],
            messages=[{"role": "user", "content": "check"}],
        )
        if async_mode
        else handler.get_available_deployments(
            model_group=model_group,
            healthy_deployments=deployments[:2],
            messages=[{"role": "user", "content": "check"}],
        )
    )
    assert blocked is None


@pytest.mark.usefixtures("frozen_latency_clock")
@pytest.mark.asyncio
async def test_router_uses_lowest_latency_deployment() -> None:
    model_group: Final = "latency-routing"
    router: Final = Router(
        model_list=[
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "mock_response": _chat_response(completion_tokens=4),
                },
                "model_info": {"id": "slow"},
            },
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "mock_response": _chat_response(completion_tokens=4),
                },
                "model_info": {"id": "fast"},
            },
        ],
        routing_strategy="latency-based-routing",
        num_retries=0,
    )
    router.lowestlatency_logger.log_success_event(
        kwargs={
            "litellm_params": {
                "metadata": {"model_group": model_group},
                "model_info": {"id": "slow"},
            }
        },
        response_obj={"usage": {"total_tokens": 1}},
        start_time=FROZEN_EPOCH,
        end_time=FROZEN_EPOCH + 10,
    )
    router.lowestlatency_logger.log_success_event(
        kwargs={
            "litellm_params": {
                "metadata": {"model_group": model_group},
                "model_info": {"id": "fast"},
            }
        },
        response_obj={"usage": {"total_tokens": 1}},
        start_time=FROZEN_EPOCH,
        end_time=FROZEN_EPOCH + 1,
    )

    selected: Final = router.get_available_deployment(model=model_group)
    response: Final = await router.acompletion(
        model=model_group,
        messages=[{"role": "user", "content": "latency check"}],
    )

    assert selected["model_info"]["id"] == "fast"
    assert response._hidden_params["model_id"] == "fast"


@pytest.mark.usefixtures("frozen_latency_clock")
@pytest.mark.asyncio
async def test_router_streaming_uses_lowest_latency_deployment() -> None:
    model_group: Final = "streaming-latency-routing"
    router: Final = Router(
        model_list=[
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "mock_response": "Hello world",
                },
                "model_info": {"id": "slow"},
            },
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "mock_response": "Hello world",
                },
                "model_info": {"id": "fast"},
            },
        ],
        routing_strategy="latency-based-routing",
        num_retries=0,
    )
    router.lowestlatency_logger.log_success_event(
        kwargs={
            "litellm_params": {
                "metadata": {"model_group": model_group},
                "model_info": {"id": "slow"},
            }
        },
        response_obj={"usage": {"total_tokens": 1}},
        start_time=FROZEN_EPOCH,
        end_time=FROZEN_EPOCH + 10,
    )
    router.lowestlatency_logger.log_success_event(
        kwargs={
            "litellm_params": {
                "metadata": {"model_group": model_group},
                "model_info": {"id": "fast"},
            }
        },
        response_obj={"usage": {"total_tokens": 1}},
        start_time=FROZEN_EPOCH,
        end_time=FROZEN_EPOCH + 1,
    )
    selected: Final = router.get_available_deployment(model=model_group)
    response: Final = await router.acompletion(
        model=model_group,
        messages=[{"role": "user", "content": "streaming latency check"}],
        stream=True,
    )
    chunks: Final = tuple([chunk async for chunk in response])

    assert selected["model_info"]["id"] == "fast"
    assert response._hidden_params["model_id"] == "fast"
    assert "".join(
        chunk.choices[0].delta.content or "" for chunk in chunks
    ) == "Hello world"


def test_latency_cache_honors_custom_ttl() -> None:
    clock: Final = Mock(return_value=100.0)
    cache: Final = DualCache(in_memory_cache=InMemoryCache(clock=clock))
    handler: Final = LowestLatencyLoggingHandler(
        router_cache=cache, routing_args={"ttl": 3}
    )

    handler.log_success_event(
        kwargs={
            "litellm_params": {
                "metadata": {"model_group": "ttl-group"},
                "model_info": {"id": "deployment"},
            }
        },
        response_obj={"usage": {"total_tokens": 1}},
        start_time=100.0,
        end_time=101.0,
    )

    latency_key: Final = "ttl-group_map"
    cached: Final = cache.get_cache(key=latency_key)
    assert isinstance(cached, dict)
    assert cached["deployment"]["latency_normalized"] == [1.0]
    assert cache.in_memory_cache.ttl_dict[latency_key] == 103.0

    clock.return_value = 104.0
    assert cache.get_cache(key=latency_key) is None


@pytest.mark.usefixtures("frozen_latency_clock")
@pytest.mark.asyncio
async def test_router_model_group_usage_increases_by_logged_tokens() -> None:
    model_group: Final = "usage-group"
    router: Final = Router(
        model_list=[
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "tpm": 100,
                    "mock_response": _chat_response(completion_tokens=5),
                },
                "model_info": {"id": "usage-deployment"},
            }
        ],
        num_retries=0,
    )

    await router.acompletion(
        model=model_group,
        messages=[{"role": "user", "content": "usage check"}],
    )
    initial_usage: Final = await router.get_model_group_usage(model_group=model_group)
    await router.acompletion(
        model=model_group,
        messages=[{"role": "user", "content": "usage check"}],
    )
    updated_usage: Final = await router.get_model_group_usage(model_group=model_group)

    assert updated_usage[0] == initial_usage[0] + 15


@pytest.mark.asyncio
@pytest.mark.parametrize("async_callback", [False, True])
@pytest.mark.parametrize("normalized_usage", [False, True])
@pytest.mark.parametrize("native_seconds", [2, 3])
async def test_responses_and_chat_latency_use_comparable_token_units(
    async_callback: bool, normalized_usage: bool, native_seconds: int
) -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    usage: Final = ResponseAPIUsage(input_tokens=10, output_tokens=100, total_tokens=110)
    native: Final = ResponsesAPIResponse(id="resp-latency", created_at=0, output=[], usage=usage)
    logged_native: Final = (
        native.model_copy(update={"usage": ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage)})
        if normalized_usage
        else native
    )
    original_usage: Final = logged_native.usage
    assert original_usage is not None
    original_fields: Final = original_usage.model_dump()
    start: Final = datetime(2026, 1, 1)
    for deployment_id, response, seconds in (
        ("native", logged_native, native_seconds),
        ("bridge", _chat_response(100), 3),
    ):
        kwargs: Final = {
            "call_type": "aresponses",
            "litellm_params": {"metadata": {"model_group": "mixed"}, "model_info": {"id": deployment_id}},
        }
        if async_callback:
            await handler.async_log_success_event(kwargs, response, start, start + timedelta(seconds=seconds))
        else:
            handler.log_success_event(kwargs, response, start, start + timedelta(seconds=seconds))
    recorded: Final = cache.get_cache(key="mixed_map")
    assert recorded["native"]["latency_normalized"] == pytest.approx([native_seconds / 100])
    assert recorded["bridge"]["latency_normalized"] == pytest.approx([3 / 100])
    assert logged_native.usage is original_usage
    assert logged_native.usage.model_dump() == original_fields
    assert native.usage is usage
    deployments: Final = [
        {"model_name": "mixed", "model_info": {"id": name}, "litellm_params": {}} for name in ("native", "bridge")
    ]
    picked: Final = handler.get_available_deployments(
        model_group="mixed", healthy_deployments=deployments, request_kwargs={"stream": False, "metadata": {}}
    )
    assert picked["model_info"]["id"] in ({"native"} if native_seconds < 3 else {"native", "bridge"})
    native_counts: Final = tuple(value for key, value in recorded["native"].items() if key != "latency_normalized")
    assert native_counts == ({"tpm": 0, "rpm": 1},)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_callback", [False, True])
@pytest.mark.parametrize(
    "response",
    [
        litellm.ModelResponse(),
        ResponsesAPIResponse(id="resp-missing", created_at=0, output=[], usage=None),
        ResponsesAPIResponse(
            id="resp-zero", created_at=0, output=[],
            usage=ResponseAPIUsage(input_tokens=10, output_tokens=0, total_tokens=10),
        ),
    ],
)
async def test_responses_without_output_tokens_keep_elapsed_seconds(
    async_callback: bool, response: litellm.ModelResponse | ResponsesAPIResponse
) -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    original_usage: Final = getattr(response, "usage", None)
    if async_callback:
        await handler.async_log_success_event(KWARGS, response, 1.0, 3.0)
    else:
        handler.log_success_event(KWARGS, response, 1.0, 3.0)
    assert _recorded_latencies(cache) == [2.0]
    assert getattr(response, "usage", None) is original_usage


@pytest.mark.usefixtures("frozen_latency_clock")
@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("preserve_new_samples", [False, True])
async def test_legacy_latency_does_not_starve_deployments_after_upgrade(
    async_mode: bool, preserve_new_samples: bool
) -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    minute: Final = FROZEN_NOW.strftime("%Y-%m-%d-%H-%M")
    legacy: Final = {
        "native": {"latency": [2.0], "time_to_first_token_seconds": [0.1], minute: {"tpm": 0, "rpm": 1}},
        "bridge": {"latency": [0.03], "time_to_first_token_seconds": [0.2], minute: {"tpm": 110, "rpm": 1}},
    }
    cache.set_cache(key="mixed_map", value=copy.deepcopy(legacy))
    deployments: Final = [
        {"model_name": "mixed", "model_info": {"id": name}, "litellm_params": {}} for name in ("native", "bridge")
    ]
    native: Final = ResponsesAPIResponse(
        id="resp-upgrade", created_at=0, output=[],
        usage=ResponseAPIUsage(input_tokens=10, output_tokens=100, total_tokens=110),
    )
    for iteration in range(2):
        bridge_kwargs: Final = {
            "litellm_params": {"metadata": {"model_group": "mixed"}, "model_info": {"id": "bridge"}},
        }
        if async_mode:
            await handler.async_log_success_event(bridge_kwargs, _chat_response(100), 0.0, 3.0)
        else:
            handler.log_success_event(bridge_kwargs, _chat_response(100), 0.0, 3.0)
        selected: Final = (
            await handler.async_get_available_deployments(model_group="mixed", healthy_deployments=deployments)
            if async_mode
            else handler.get_available_deployments(model_group="mixed", healthy_deployments=deployments)
        )
        assert selected["model_info"]["id"] == "native"
        native_kwargs: Final = {
            "litellm_params": {"metadata": {"model_group": "mixed"}, "model_info": {"id": "native"}},
        }
        if async_mode:
            await handler.async_log_success_event(native_kwargs, native, 0.0, 2.0)
        else:
            handler.log_success_event(native_kwargs, native, 0.0, 2.0)
        recorded: Final = copy.deepcopy(cache.get_cache(key="mixed_map"))
        assert recorded["native"]["latency_normalized"] == pytest.approx(
            [0.02] * (iteration + 1 if preserve_new_samples else 1)
        )
        assert recorded["native"]["latency"] == [2.0]
        assert recorded["native"]["time_to_first_token_seconds"] == [0.1]
        assert recorded["bridge"]["time_to_first_token_seconds"] == [0.2]
        assert recorded["native"][minute] == {"tpm": 0, "rpm": iteration + 2}
        assert recorded["bridge"][minute] == {"tpm": 110 + (iteration + 1) * 110, "rpm": iteration + 2}
        streaming: Final = handler.get_available_deployments(
            model_group="mixed", healthy_deployments=deployments, request_kwargs={"stream": True}
        )
        assert streaming["model_info"]["id"] == "native"
        cache.set_cache(
            key="mixed_map",
            value={
                name: {**(recorded[name] if preserve_new_samples else legacy[name]), minute: recorded[name][minute]}
                for name in ("native", "bridge")
            },
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True])
async def test_normalized_latency_window_evicts_samples_without_changing_legacy_data(async_mode: bool) -> None:
    cache: Final = DualCache()
    cache.set_cache(key="gemini-embedding-001_map", value={DEPLOYMENT_ID: {"latency": [2.0]}})
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache, routing_args={"max_latency_list_size": 2})
    for elapsed, expected in ((2.0, [0.02]), (3.0, [0.02, 0.03]), (4.0, [0.03, 0.04])):
        if async_mode:
            await handler.async_log_success_event(KWARGS, _chat_response(100), 0.0, elapsed)
        else:
            handler.log_success_event(KWARGS, _chat_response(100), 0.0, elapsed)
        recorded: Final = cache.get_cache(key="gemini-embedding-001_map")[DEPLOYMENT_ID]
        assert recorded["latency_normalized"] == pytest.approx(expected)
        assert recorded["latency"] == [2.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("existing_samples", [(), (0.02, 0.03)])
async def test_timeout_penalty_updates_normalized_latency_and_avoids_failed_deployment(
    existing_samples: tuple[float, ...],
) -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache, routing_args={"max_latency_list_size": 2})
    cache.set_cache(
        key="mixed_map",
        value={
            "native": {"latency": [0.001], "latency_normalized": list(existing_samples)},
            "bridge": {"latency": [2.0], "latency_normalized": [0.04]},
        },
    )
    await handler.async_log_failure_event(
        kwargs={
            "exception": litellm.Timeout(message="request timed out", model="test", llm_provider="openai"),
            "litellm_params": {"metadata": {"model_group": "mixed"}, "model_info": {"id": "native"}},
        },
        response_obj=None, start_time=0.0, end_time=3.0,
    )
    recorded: Final = cache.get_cache(key="mixed_map")["native"]
    assert recorded["latency_normalized"] == [*existing_samples[-1:], 1000.0]
    assert recorded["latency"] == [0.001]
    selected: Final = await handler.async_get_available_deployments(
        model_group="mixed",
        healthy_deployments=[{"model_info": {"id": name}, "litellm_params": {}} for name in ("native", "bridge")],
    )
    assert selected["model_info"]["id"] == "bridge"


async def _log_speech_clip(
    handler: LowestLatencyLoggingHandler, sync_mode: bool, seconds: float, metadata: Mapping[str, object]
) -> None:
    kwargs: Final = {
        "litellm_params": {"metadata": {"model_group": "tts", **metadata}, "model_info": {"id": DEPLOYMENT_ID}}
    }
    clip: Final = HttpxBinaryResponseContent(httpx.Response(status_code=200, content=b"audio"))
    if sync_mode:
        handler.log_success_event(kwargs, clip, 0.0, seconds)
    else:
        await handler.async_log_success_event(kwargs, clip, 0.0, seconds)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_speech_clip_the_caller_hung_up_on_counts_its_request_but_not_its_latency(sync_mode: bool) -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    await _log_speech_clip(handler, sync_mode, seconds=6.0, metadata={})
    await _log_speech_clip(handler, sync_mode, seconds=1.0, metadata={"client_disconnected": True})

    recorded: Final = cache.get_cache(key="tts_map")[DEPLOYMENT_ID]
    assert recorded["latency_normalized"] == [pytest.approx(6.0)]
    assert sum(minute["rpm"] for minute in recorded.values() if isinstance(minute, dict)) == 2


def test_request_supplied_cache_hit_still_records_the_provider_call() -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    model_group: Final = "forged-cache-hit"
    start: Final = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end: Final = start + timedelta(seconds=2)
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=start,
        litellm_call_id="forged-cache-hit",
        function_id="forged-cache-hit",
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        optional_params={"cache_hit": True},
        custom_llm_provider="openai",
        litellm_params={"metadata": {"model_group": model_group}, "model_info": {"id": DEPLOYMENT_ID}},
    )
    response: Final = _chat_response(completion_tokens=5)
    logging_obj.prepare_response_cost(response, end)

    logging_obj._success_handler_helper_fn(result=response, start_time=start, end_time=end)
    handler.log_success_event(logging_obj.model_call_details, response, start, end)

    recorded: Final = cache.get_cache(key=f"{model_group}_map")[DEPLOYMENT_ID]
    assert recorded["latency_normalized"] == [pytest.approx(2.0 / 5)]
    assert [minute for minute in recorded.values() if isinstance(minute, dict)] == [{"tpm": 15, "rpm": 1}]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_response_cache_hit_adds_no_latency_sample_and_no_deployment_usage(sync_mode: bool) -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    model_group: Final = "cached-chat"
    kwargs: Final = {"litellm_params": {"metadata": {"model_group": model_group}, "model_info": {"id": DEPLOYMENT_ID}}}
    provider_call: Final = (kwargs, _chat_response(completion_tokens=5), 0.0, 2.0)
    cache_hit: Final = ({**kwargs, "cache_hit": True}, _chat_response(completion_tokens=5), 0.0, 0.001)
    for logged in (provider_call, cache_hit, cache_hit):
        if sync_mode:
            handler.log_success_event(*logged)
        else:
            await handler.async_log_success_event(*logged)

    recorded: Final = cache.get_cache(key=f"{model_group}_map")[DEPLOYMENT_ID]
    assert recorded["latency_normalized"] == [pytest.approx(2.0 / 5)]
    assert [minute for minute in recorded.values() if isinstance(minute, dict)] == [{"tpm": 15, "rpm": 1}]


CAPPED_GROUP: Final = "capped-latency-group"
FAST_CAPPED_ID: Final = "fast-capped"
SLOW_SPARE_ID: Final = "slow-spare"
CAPPED_MINUTE: Final = datetime(2026, 3, 2, 9, 15, 30)
SUCCESS_TOKENS: Final = 20


class _MinuteClock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def outage_redis() -> tuple[RedisCache, FakeServer]:
    server: Final = FakeServer()
    redis_cache: Final = RedisCache(
        host="latency-outage-fixture", connection_pool=FakeSyncRedis(server=server).connection_pool
    )
    litellm.in_memory_llm_clients_cache.set_cache(
        key=redis_cache._get_async_client_cache_key(), value=FakeAsyncRedis(server=server)
    )
    return redis_cache, server


def _capped_deployments(limits: Mapping[str, int]) -> tuple[Mapping[str, object], ...]:
    return (
        {
            "model_name": CAPPED_GROUP,
            "litellm_params": {"model": "openai/fast", **limits},
            "model_info": {"id": FAST_CAPPED_ID},
        },
        {"model_name": CAPPED_GROUP, "litellm_params": {"model": "openai/slow"}, "model_info": {"id": SLOW_SPARE_ID}},
    )


def _capped_kwargs(deployment_id: str) -> Mapping[str, object]:
    return {"litellm_params": {"metadata": {"model_group": CAPPED_GROUP}, "model_info": {"id": deployment_id}}}


async def _log_successes(
    handler: LowestLatencyLoggingHandler,
    deployment_id: str,
    count: int,
    seconds: float,
    sync_mode: bool,
    total_tokens: int = SUCCESS_TOKENS,
) -> None:
    response: Final = litellm.ModelResponse(
        model="gpt-4o-mini",
        choices=[
            litellm.Choices(finish_reason="stop", index=0, message=litellm.Message(content="hi", role="assistant"))
        ],
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=10, total_tokens=total_tokens),
    )
    for _ in range(count):
        if sync_mode:
            handler.log_success_event(_capped_kwargs(deployment_id), response, 0.0, seconds)
        else:
            await handler.async_log_success_event(_capped_kwargs(deployment_id), response, 0.0, seconds)


async def _picked(
    handler: LowestLatencyLoggingHandler, deployments: Sequence[Mapping[str, object]], sync_mode: bool
) -> str | None:
    picked: Final = (
        handler.get_available_deployments(model_group=CAPPED_GROUP, healthy_deployments=list(deployments))
        if sync_mode
        else await handler.async_get_available_deployments(
            model_group=CAPPED_GROUP, healthy_deployments=list(deployments)
        )
    )
    return None if picked is None else picked["model_info"]["id"]


def _worker(redis_cache: RedisCache | None, clock: _MinuteClock) -> LowestLatencyLoggingHandler:
    return LowestLatencyLoggingHandler(
        router_cache=DualCache(redis_cache=redis_cache, in_memory_cache=InMemoryCache()), clock=clock
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize("shared", [True, False], ids=["shared-redis", "no-redis"])
async def test_workers_sharing_redis_skip_a_deployment_their_successes_filled_together(
    router_redis: tuple[RedisCache, object], sync_mode: bool, shared: bool
) -> None:
    redis_cache: Final = router_redis[0] if shared else None
    clock: Final = _MinuteClock(CAPPED_MINUTE)
    first: Final = _worker(redis_cache, clock)
    second: Final = _worker(redis_cache, clock)
    deployments: Final = _capped_deployments({"rpm": 3})
    await _log_successes(second, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=sync_mode)
    await _log_successes(first, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=sync_mode)
    await _log_successes(first, FAST_CAPPED_ID, 2, seconds=1.0, sync_mode=sync_mode)
    await _log_successes(second, FAST_CAPPED_ID, 1, seconds=1.0, sync_mode=sync_mode)

    expected: Final = SLOW_SPARE_ID if shared else FAST_CAPPED_ID
    assert await _picked(first, deployments, sync_mode) == expected
    assert await _picked(second, deployments, sync_mode) == expected

    await _log_successes(first, FAST_CAPPED_ID, 1, seconds=1.0, sync_mode=sync_mode)

    assert await _picked(first, deployments, sync_mode) == SLOW_SPARE_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"rpm": 3}, SLOW_SPARE_ID),
        ({"rpm": 4}, FAST_CAPPED_ID),
        ({"tpm": 3 * SUCCESS_TOKENS - 1}, SLOW_SPARE_ID),
        ({"tpm": 3 * SUCCESS_TOKENS}, FAST_CAPPED_ID),
    ],
    ids=["rpm-at-cap", "rpm-under-cap", "tpm-over-cap", "tpm-at-cap"],
)
async def test_another_workers_successes_count_against_limits_at_the_same_boundary_as_local_ones(
    router_redis: tuple[RedisCache, object], sync_mode: bool, limits: Mapping[str, int], expected: str
) -> None:
    clock: Final = _MinuteClock(CAPPED_MINUTE)
    serving: Final = _worker(router_redis[0], clock)
    routing: Final = _worker(router_redis[0], clock)
    deployments: Final = _capped_deployments(limits)
    await _log_successes(routing, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=sync_mode)
    await _log_successes(serving, FAST_CAPPED_ID, 3, seconds=1.0, sync_mode=sync_mode)

    assert await _picked(routing, deployments, sync_mode) == expected


@pytest.mark.asyncio
async def test_failed_calls_on_another_worker_do_not_count_against_limits(
    router_redis: tuple[RedisCache, object],
) -> None:
    clock: Final = _MinuteClock(CAPPED_MINUTE)
    failing: Final = _worker(router_redis[0], clock)
    routing: Final = _worker(router_redis[0], clock)
    await _log_successes(routing, FAST_CAPPED_ID, 1, seconds=1.0, sync_mode=False)
    await _log_successes(routing, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=False)
    for _ in range(3):
        await failing.async_log_failure_event(
            kwargs={
                **_capped_kwargs(FAST_CAPPED_ID),
                "exception": litellm.Timeout(message="request timed out", model="fast", llm_provider="openai"),
            },
            response_obj=None,
            start_time=0.0,
            end_time=3.0,
        )

    assert await _picked(routing, _capped_deployments({"rpm": 2}), sync_mode=False) == FAST_CAPPED_ID


@pytest.mark.asyncio
async def test_shared_counts_start_over_when_the_minute_rolls(router_redis: tuple[RedisCache, object]) -> None:
    clock: Final = _MinuteClock(CAPPED_MINUTE)
    serving: Final = _worker(router_redis[0], clock)
    routing: Final = _worker(router_redis[0], clock)
    deployments: Final = _capped_deployments({"rpm": 3})
    await _log_successes(routing, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=False)
    await _log_successes(serving, FAST_CAPPED_ID, 3, seconds=1.0, sync_mode=False)
    assert await _picked(routing, deployments, sync_mode=False) == SLOW_SPARE_ID

    clock.now = CAPPED_MINUTE + timedelta(minutes=1)

    assert await _picked(routing, deployments, sync_mode=False) == FAST_CAPPED_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("connected_while_counting", "connected_while_routing"),
    [(True, False), (False, True)],
    ids=["read-outage", "write-outage"],
)
async def test_a_redis_outage_keeps_enforcing_this_workers_own_counts(
    outage_redis: tuple[RedisCache, FakeServer],
    sync_mode: bool,
    connected_while_counting: bool,
    connected_while_routing: bool,
) -> None:
    redis_cache, server = outage_redis
    handler: Final = _worker(redis_cache, _MinuteClock(CAPPED_MINUTE))
    server.connected = connected_while_counting
    await _log_successes(handler, FAST_CAPPED_ID, 3, seconds=1.0, sync_mode=sync_mode)
    await _log_successes(handler, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=sync_mode)
    server.connected = connected_while_routing

    assert await _picked(handler, _capped_deployments({"rpm": 3}), sync_mode) == SLOW_SPARE_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_zero_token_successes_on_another_worker_still_count_against_rpm(
    router_redis: tuple[RedisCache, object], sync_mode: bool
) -> None:
    clock: Final = _MinuteClock(CAPPED_MINUTE)
    serving: Final = _worker(router_redis[0], clock)
    routing: Final = _worker(router_redis[0], clock)
    await _log_successes(routing, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=sync_mode)
    await _log_successes(serving, FAST_CAPPED_ID, 3, seconds=1.0, sync_mode=sync_mode, total_tokens=0)

    assert await _picked(routing, _capped_deployments({"rpm": 3, "tpm": 1}), sync_mode) == SLOW_SPARE_ID
    assert await _picked(routing, _capped_deployments({"rpm": 4, "tpm": 1}), sync_mode) == FAST_CAPPED_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_signed_token_counts_add_up_across_workers_as_they_do_locally(
    router_redis: tuple[RedisCache, object], sync_mode: bool
) -> None:
    clock: Final = _MinuteClock(CAPPED_MINUTE)
    serving: Final = _worker(router_redis[0], clock)
    routing: Final = _worker(router_redis[0], clock)
    deployments: Final = _capped_deployments({"tpm": 3 * SUCCESS_TOKENS - 1})
    await _log_successes(routing, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=sync_mode)
    await _log_successes(serving, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=sync_mode)
    await _log_successes(serving, FAST_CAPPED_ID, 3, seconds=1.0, sync_mode=sync_mode)
    assert await _picked(routing, deployments, sync_mode) == SLOW_SPARE_ID

    await _log_successes(serving, FAST_CAPPED_ID, 1, seconds=1.0, sync_mode=sync_mode, total_tokens=-SUCCESS_TOKENS)

    assert await _picked(serving, deployments, sync_mode) == FAST_CAPPED_ID
    assert await _picked(routing, deployments, sync_mode) == FAST_CAPPED_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_unreadable_shared_counts_leave_each_worker_on_its_own_count(
    router_redis: tuple[RedisCache, object], sync_mode: bool
) -> None:
    redis_cache: Final = router_redis[0]
    clock: Final = _MinuteClock(CAPPED_MINUTE)
    serving: Final = _worker(redis_cache, clock)
    fresh: Final = _worker(redis_cache, clock)
    deployments: Final = _capped_deployments({"rpm": 3})
    await _log_successes(fresh, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=sync_mode)
    await _log_successes(serving, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=sync_mode)
    await _log_successes(serving, FAST_CAPPED_ID, 3, seconds=1.0, sync_mode=sync_mode)
    shared_keys: Final = await redis_cache.async_scan_iter("lowest_latency_usage")
    assert shared_keys
    for key in shared_keys:
        await redis_cache.async_set_cache(key.decode() if isinstance(key, bytes) else key, "not-a-count")

    assert await _picked(serving, deployments, sync_mode) == SLOW_SPARE_ID
    assert await _picked(fresh, deployments, sync_mode) == FAST_CAPPED_ID


SHARED_INSTANT: Final = datetime(2026, 3, 2, 9, 15, 30, tzinfo=timezone.utc)
FIVE_THIRTY_AHEAD: Final = timezone(timedelta(hours=5, minutes=30))


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"rpm": 3}, SLOW_SPARE_ID),
        ({"rpm": 4}, FAST_CAPPED_ID),
        ({"tpm": 3 * SUCCESS_TOKENS - 1}, SLOW_SPARE_ID),
        ({"tpm": 3 * SUCCESS_TOKENS}, FAST_CAPPED_ID),
    ],
    ids=["rpm-at-cap", "rpm-under-cap", "tpm-over-cap", "tpm-at-cap"],
)
async def test_workers_in_different_timezones_share_one_count_for_the_same_minute(
    router_redis: tuple[RedisCache, object], sync_mode: bool, limits: Mapping[str, int], expected: str
) -> None:
    serving: Final = _worker(router_redis[0], _MinuteClock(SHARED_INSTANT))
    routing: Final = _worker(router_redis[0], _MinuteClock(SHARED_INSTANT.astimezone(FIVE_THIRTY_AHEAD)))
    await _log_successes(routing, SLOW_SPARE_ID, 1, seconds=50.0, sync_mode=sync_mode)
    await _log_successes(serving, FAST_CAPPED_ID, 3, seconds=1.0, sync_mode=sync_mode)

    assert await _picked(routing, _capped_deployments(limits), sync_mode) == expected


@pytest.mark.parametrize("limit", ["rpm", "tpm"])
@pytest.mark.parametrize("configured_on", ["deployment", "litellm_params", "model_info"])
@pytest.mark.parametrize("messages", [[{"role": "user", "content": "hi"}], None], ids=["with-tokens", "tokenless"])
async def test_a_deployment_limited_to_zero_is_skipped_even_when_it_is_the_fastest(
    limit: str, configured_on: str, messages: list[dict[str, str]] | None
) -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    cache.set_cache(
        key="group_map",
        value={"zero-limit": {"latency_normalized": [0.01]}, "no-limit": {"latency_normalized": [5.0]}},
    )
    zero_limit: Final[dict[str, dict[str, object]]] = {
        "deployment": {},
        "litellm_params": {"model": "openai/gpt-4o"},
        "model_info": {"id": "zero-limit"},
    }
    zero_limit[configured_on][limit] = 0
    selected: Final = await handler.async_get_available_deployments(
        model_group="group",
        healthy_deployments=[
            {**zero_limit["deployment"], "litellm_params": zero_limit["litellm_params"], "model_info": zero_limit["model_info"]},
            {"litellm_params": {"model": "openai/gpt-4o"}, "model_info": {"id": "no-limit"}},
        ],
        messages=messages,
    )
    assert selected is not None
    assert selected["model_info"]["id"] == "no-limit"


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_latency_based_routing_avoids_busy_deployment_when_another_is_idle(sync_mode: bool) -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    cache.set_cache(
        key="busy-group_map",
        value={
            "fast": {"latency_normalized": [0.05]},
            "idle": {"latency_normalized": [0.08]},
        },
    )
    deployments: Final = [
        {"model_name": "busy-group", "litellm_params": {"model": "openai/fast"}, "model_info": {"id": "fast"}},
        {"model_name": "busy-group", "litellm_params": {"model": "openai/idle"}, "model_info": {"id": "idle"}},
    ]

    picked = (
        handler.get_available_deployments(model_group="busy-group", healthy_deployments=deployments)
        if sync_mode
        else await handler.async_get_available_deployments(model_group="busy-group", healthy_deployments=deployments)
    )
    assert picked is not None and picked["model_info"]["id"] == "fast"

    # Put 1 active request in flight on "fast": effective score becomes 0.05 * (1 + 1) = 0.10 > 0.08
    call_kwargs: Final = {
        "litellm_call_id": "call-in-flight-1",
        "litellm_params": {"metadata": {"model_group": "busy-group"}, "model_info": {"id": "fast"}},
    }
    handler.log_pre_api_call("openai/fast", [], call_kwargs)

    picked_busy = (
        handler.get_available_deployments(model_group="busy-group", healthy_deployments=deployments)
        if sync_mode
        else await handler.async_get_available_deployments(model_group="busy-group", healthy_deployments=deployments)
    )
    assert picked_busy is not None and picked_busy["model_info"]["id"] == "idle"

    # Once the active request finishes, "fast" wins again
    response: Final = _chat_response(completion_tokens=1)
    if sync_mode:
        handler.log_success_event(call_kwargs, response, 0.0, 0.05)
    else:
        await handler.async_log_success_event(call_kwargs, response, 0.0, 0.05)

    picked_after = (
        handler.get_available_deployments(model_group="busy-group", healthy_deployments=deployments)
        if sync_mode
        else await handler.async_get_available_deployments(model_group="busy-group", healthy_deployments=deployments)
    )
    assert picked_after is not None and picked_after["model_info"]["id"] == "fast"


@pytest.mark.asyncio
async def test_latency_based_routing_streaming_ttft_accounts_for_in_flight() -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    cache.set_cache(
        key="stream-group_map",
        value={
            "fast": {"time_to_first_token_seconds": [0.10]},
            "idle": {"time_to_first_token_seconds": [0.15]},
        },
    )
    deployments: Final = [
        {"model_name": "stream-group", "litellm_params": {"model": "openai/fast"}, "model_info": {"id": "fast"}},
        {"model_name": "stream-group", "litellm_params": {"model": "openai/idle"}, "model_info": {"id": "idle"}},
    ]
    call_kwargs: Final = {
        "litellm_call_id": "stream-call-1",
        "litellm_params": {"metadata": {"model_group": "stream-group"}, "model_info": {"id": "fast"}},
    }
    handler.log_pre_api_call("openai/fast", [], call_kwargs)

    picked: Final = await handler.async_get_available_deployments(
        model_group="stream-group",
        healthy_deployments=deployments,
        request_kwargs={"stream": True},
    )
    assert picked is not None and picked["model_info"]["id"] == "idle"


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_latency_based_routing_releases_in_flight_on_non_timeout_failure(sync_mode: bool) -> None:
    cache: Final = DualCache()
    handler: Final = LowestLatencyLoggingHandler(router_cache=cache)
    cache.set_cache(
        key="fail-group_map",
        value={
            "fast": {"latency_normalized": [0.05]},
            "idle": {"latency_normalized": [0.08]},
        },
    )
    deployments: Final = [
        {"model_name": "fail-group", "litellm_params": {"model": "openai/fast"}, "model_info": {"id": "fast"}},
        {"model_name": "fail-group", "litellm_params": {"model": "openai/idle"}, "model_info": {"id": "idle"}},
    ]
    call_kwargs: Final = {
        "litellm_call_id": "fail-call-1",
        "exception": RuntimeError("boom"),
        "litellm_params": {"metadata": {"model_group": "fail-group"}, "model_info": {"id": "fast"}},
    }
    handler.log_pre_api_call("openai/fast", [], call_kwargs)

    during: Final = (
        handler.get_available_deployments(model_group="fail-group", healthy_deployments=deployments)
        if sync_mode
        else await handler.async_get_available_deployments(model_group="fail-group", healthy_deployments=deployments)
    )
    assert during is not None and during["model_info"]["id"] == "idle"

    if sync_mode:
        handler.log_failure_event(call_kwargs, None, 0.0, 0.1)
    else:
        await handler.async_log_failure_event(call_kwargs, None, 0.0, 0.1)

    after: Final = (
        handler.get_available_deployments(model_group="fail-group", healthy_deployments=deployments)
        if sync_mode
        else await handler.async_get_available_deployments(model_group="fail-group", healthy_deployments=deployments)
    )
    assert after is not None and after["model_info"]["id"] == "fast"


@pytest.mark.asyncio
@pytest.mark.parametrize("buffer", [0.0, 0.5], ids=["no-buffer", "buffer-0.5"])
async def test_router_latency_spreads_concurrent_burst_across_idle_deployments(
    monkeypatch: pytest.MonkeyPatch, buffer: float
) -> None:
    """Concurrent requests arriving before any finishes spread across all idle deployments (#62600)."""
    deployments: Final = [
        {
            "model_name": "burst-model",
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "api_base": f"https://engine-{i}.example.com/v1",
                "api_key": "sk-test",
            },
            "model_info": {"id": f"engine-{i}"},
        }
        for i in range(4)
    ]
    router: Final = Router(
        model_list=deployments,
        routing_strategy="latency-based-routing",
        routing_strategy_args={"lowest_latency_buffer": buffer},
        num_retries=0,
    )

    entered: Final[list[str]] = []
    all_entered: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def fake_acompletion(*args: object, **kwargs: object) -> litellm.ModelResponse:
        del args
        model_id = str(kwargs["model_info"]["id"])  # type: ignore[index]
        entered.append(model_id)
        if len(entered) == 4:
            all_entered.set()
        await release.wait()
        return _chat_response(completion_tokens=10)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    tasks: Final = [
        asyncio.create_task(
            router.acompletion(
                model="burst-model",
                messages=[{"role": "user", "content": f"hi {i}"}],
            )
        )
        for i in range(4)
    ]
    await asyncio.wait_for(all_entered.wait(), timeout=5.0)
    assert set(entered) == {"engine-0", "engine-1", "engine-2", "engine-3"}
    release.set()
    await asyncio.gather(*tasks)
