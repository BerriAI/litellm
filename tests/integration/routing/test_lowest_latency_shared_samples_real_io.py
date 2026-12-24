from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

import pytest
from redis import Redis

import litellm
from litellm.caching.caching import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.router_strategy.lowest_latency import LowestLatencyLoggingHandler
from tests.integration._support.redis_process import OwnedRedis, owned_redis

_GROUP: Final = "shared-latency"
_LATENCY_KEY: Final = f"{_GROUP}_map"


@pytest.fixture
def redis_server(tmp_path: Path) -> Iterator[OwnedRedis]:
    with owned_redis(tmp_path) as server:
        yield server


def _worker(server: OwnedRedis) -> LowestLatencyLoggingHandler:
    return LowestLatencyLoggingHandler(
        router_cache=DualCache(redis_cache=RedisCache(host=server.host, port=server.port))
    )


def _call(deployment_id: str) -> Mapping[str, object]:
    return {"litellm_params": {"metadata": {"model_group": _GROUP}, "model_info": {"id": deployment_id}}}


async def _succeed(
    worker: LowestLatencyLoggingHandler, deployment_id: str, seconds: float, sync_mode: bool = False
) -> None:
    streamed: Final = {**_call(deployment_id), "stream": True, "completion_start_time": seconds / 2}
    if sync_mode:
        worker.log_success_event(streamed, litellm.EmbeddingResponse(), 0.0, seconds)
    else:
        await worker.async_log_success_event(streamed, litellm.EmbeddingResponse(), 0.0, seconds)


async def _time_out(worker: LowestLatencyLoggingHandler, deployment_id: str) -> None:
    timeout: Final = litellm.Timeout(message="request timed out", model="slow", llm_provider="openai")
    await worker.async_log_failure_event({**_call(deployment_id), "exception": timeout}, None, 0.0, 3.0)


async def _shared_samples(server: OwnedRedis, field: str) -> Mapping[str, list[float]]:
    shared: Final = await _worker(server).router_cache.async_get_cache(_LATENCY_KEY)
    return {deployment_id: recorded[field] for deployment_id, recorded in shared.items() if field in recorded}


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_workers_add_their_samples_to_the_shared_latency_map(redis_server: OwnedRedis, sync_mode: bool) -> None:
    first: Final = _worker(redis_server)
    second: Final = _worker(redis_server)
    await _succeed(first, "only-first", 1.0, sync_mode)
    await _succeed(second, "both", 2.0, sync_mode)
    await _succeed(first, "both", 4.0, sync_mode)
    await _time_out(second, "both")

    assert await _shared_samples(redis_server, "latency_normalized") == {
        "only-first": [1.0],
        "both": [2.0, 4.0, 1000.0],
    }
    assert await _shared_samples(redis_server, "time_to_first_token_seconds") == {
        "only-first": [0.5],
        "both": [1.0, 2.0],
    }


@pytest.mark.asyncio
async def test_concurrent_samples_all_reach_the_shared_map_until_the_window_is_full(redis_server: OwnedRedis) -> None:
    workers: Final = (_worker(redis_server), _worker(redis_server))
    window: Final = workers[0].routing_args.max_latency_list_size
    await _succeed(workers[0], "both", 100.0)
    await asyncio.gather(*(_succeed(workers[index % 2], "both", float(index)) for index in range(window)))

    shared: Final = await _shared_samples(redis_server, "latency_normalized")
    assert sorted(shared["both"]) == [float(index) for index in range(window)]


@pytest.mark.asyncio
async def test_recording_a_sample_does_not_extend_the_shared_window(redis_server: OwnedRedis) -> None:
    with Redis(host=redis_server.host, port=redis_server.port) as client:
        worker: Final = _worker(redis_server)
        await _succeed(worker, "both", 1.0)
        assert 0 < client.pttl(_LATENCY_KEY) <= worker.routing_args.ttl * 1000

        client.pexpire(_LATENCY_KEY, 60_000)
        await _succeed(worker, "both", 2.0)

        assert 0 < client.pttl(_LATENCY_KEY) <= 60_000
        assert await _shared_samples(redis_server, "latency_normalized") == {"both": [1.0, 2.0]}
