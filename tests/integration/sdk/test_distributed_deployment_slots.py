import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Final

import pytest
from integration._support.redis_process import OwnedRedis, owned_redis

import litellm


def _worker(cleanup: AsyncExitStack, redis: OwnedRedis | None, deployment: str) -> litellm.Router:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "group",
                "model_info": {"id": deployment},
                "litellm_params": {
                    "model": "hosted_vllm/local",
                    "api_key": "<API_KEY>",
                    "distributed_max_parallel_requests": 1,
                },
            }
        ],
        redis_host=redis.host if redis else None,
        redis_port=redis.port if redis else None,
        num_retries=0,
        disable_cooldowns=True,
    )
    cache: Final = router.health().store.redis_cache
    if cache is not None:
        cleanup.push_async_callback(cache.disconnect)
    cleanup.callback(router.retire)
    return router


async def _stream(router: litellm.Router) -> litellm.CustomStreamWrapper:
    return await router.acompletion(
        model="group", messages=[{"role": "user", "content": "hi"}], stream=True, mock_response="hello"
    )


@pytest.mark.asyncio
async def test_workers_share_capacity_only_for_the_same_deployment(tmp_path: Path) -> None:
    with owned_redis(tmp_path) as redis:
        async with AsyncExitStack() as cleanup:
            first: Final = _worker(cleanup, redis, "one")
            second: Final = _worker(cleanup, redis, "one")
            other: Final = _worker(cleanup, redis, "two")
            held: Final = await _stream(first)
            cleanup.push_async_callback(held.aclose)
            with pytest.raises(litellm.RateLimitError) as full:
                await _stream(second)
            assert full.value.status_code == 429
            await (await _stream(other)).aclose()
            await held.aclose()
            replacement: Final = await _stream(second)
            await held.aclose()
            with pytest.raises(litellm.RateLimitError):
                await _stream(first)
            await replacement.aclose()
            await (await _stream(first)).aclose()


@pytest.mark.asyncio
async def test_shared_limit_requires_redis() -> None:
    async with AsyncExitStack() as cleanup:
        with pytest.raises(litellm.ServiceUnavailableError) as unavailable:
            await _stream(_worker(cleanup, None, "one"))
        assert unavailable.value.status_code == 503


@pytest.mark.asyncio
async def test_only_one_concurrent_worker_can_take_the_last_slot(tmp_path: Path) -> None:
    with owned_redis(tmp_path) as redis:
        async with AsyncExitStack() as cleanup:
            workers: Final = tuple(_worker(cleanup, redis, "same") for _ in range(4))
            results: Final = await asyncio.gather(*(_stream(worker) for worker in workers), return_exceptions=True)
            accepted: Final = tuple(item for item in results if isinstance(item, litellm.CustomStreamWrapper))
            for stream in accepted:
                await stream.aclose()
            assert len(accepted) == 1
            assert sum(isinstance(item, litellm.RateLimitError) for item in results) == 3


@pytest.mark.asyncio
async def test_shared_limit_rejects_new_calls_when_redis_stops(tmp_path: Path) -> None:
    with owned_redis(tmp_path) as redis:
        async with AsyncExitStack() as cleanup:
            worker: Final = _worker(cleanup, redis, "one")
            await (await _stream(worker)).aclose()
            redis.stop()
            with pytest.raises(litellm.ServiceUnavailableError) as unavailable:
                await _stream(worker)
            assert unavailable.value.status_code == 503
