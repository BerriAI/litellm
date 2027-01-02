from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final

import pytest
import redis
from redis import Redis
from redis.exceptions import ResponseError

import litellm
from litellm.caching.caching import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.router_strategy.lowest_latency import LowestLatencyLoggingHandler
from tests.integration._support.redis_process import OwnedRedis, owned_redis

_GROUP: Final = "shared-latency"
_LATENCY_KEY: Final = f"{_GROUP}_map"
_SCRIPTLESS_USER: Final = "scriptless"


@pytest.fixture
def redis_server(tmp_path: Path) -> Iterator[OwnedRedis]:
    with owned_redis(tmp_path) as server:
        yield server


def _worker(server: OwnedRedis, username: str | None = None) -> LowestLatencyLoggingHandler:
    login: Final = {} if username is None else {"username": username, "password": ""}
    return LowestLatencyLoggingHandler(
        router_cache=DualCache(redis_cache=RedisCache(host=server.host, port=server.port, **login))
    )


def _call(deployment_id: str) -> Mapping[str, object]:
    return {"litellm_params": {"metadata": {"model_group": _GROUP}, "model_info": {"id": deployment_id}}}


def _deployment(deployment_id: str) -> Mapping[str, object]:
    return {"model_name": _GROUP, "litellm_params": {"model": "openai/stub"}, "model_info": {"id": deployment_id}}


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
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_worker_routes_on_latency_only_another_worker_measured(
    redis_server: OwnedRedis, sync_mode: bool
) -> None:
    first: Final = _worker(redis_server)
    second: Final = _worker(redis_server)
    await _succeed(second, "fast", 0.1, sync_mode)
    await _succeed(first, "slow", 5.0, sync_mode)
    await _succeed(second, "fast", 0.1, sync_mode)
    deployments: Final = [_deployment("slow"), _deployment("fast")]

    picks: Final = [
        (await second.async_get_available_deployments(_GROUP, deployments, messages=[]))["model_info"]["id"]
        for _ in range(10)
    ]

    assert picks == ["fast"] * 10


@pytest.mark.asyncio
async def test_a_timed_out_deployment_gets_traffic_again_after_the_window_while_its_group_stays_busy(
    redis_server: OwnedRedis,
) -> None:
    worker: Final = LowestLatencyLoggingHandler(
        router_cache=DualCache(redis_cache=RedisCache(host=redis_server.host, port=redis_server.port)),
        routing_args={"ttl": 1},
    )
    deployments: Final = [_deployment("healthy"), _deployment("recovered")]
    await _succeed(worker, "healthy", 1.0)
    await _time_out(worker, "recovered")
    windows_to_wait: Final = 5
    deadline: Final = asyncio.get_running_loop().time() + windows_to_wait * worker.routing_args.ttl

    while asyncio.get_running_loop().time() < deadline:
        await _succeed(worker, "healthy", 1.0)
        picked = await worker.async_get_available_deployments(_GROUP, deployments, messages=[])
        if picked["model_info"]["id"] == "recovered":
            return
        await asyncio.sleep(0.02)

    pytest.fail(f"no traffic to the recovered deployment in {windows_to_wait} windows")


@pytest.mark.asyncio
async def test_a_worker_drops_a_timeout_the_shared_map_no_longer_holds(redis_server: OwnedRedis) -> None:
    with Redis(host=redis_server.host, port=redis_server.port) as client:
        worker: Final = _worker(redis_server)
        await _succeed(worker, "healthy", 1.0)
        await _time_out(worker, "recovered")
        client.delete(_LATENCY_KEY)
        await _succeed(worker, "healthy", 1.0)

    local: Final = await worker.router_cache.async_get_cache(_LATENCY_KEY, local_only=True)
    assert {deployment_id: recorded.get("latency_normalized") for deployment_id, recorded in local.items()} == {
        "healthy": [1.0],
        "recovered": None,
    }


@pytest.mark.asyncio
async def test_a_shared_map_saved_without_an_expiry_gets_the_window(redis_server: OwnedRedis) -> None:
    with Redis(host=redis_server.host, port=redis_server.port) as client:
        worker: Final = _worker(redis_server)
        await _succeed(worker, "both", 1.0)
        client.persist(_LATENCY_KEY)
        await _succeed(worker, "both", 2.0)

        assert 0 < client.pttl(_LATENCY_KEY) <= worker.routing_args.ttl * 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_redis_that_refuses_scripts_still_gets_the_workers_map(
    redis_server: OwnedRedis, sync_mode: bool
) -> None:
    with Redis(host=redis_server.host, port=redis_server.port) as client:
        client.acl_setuser(_SCRIPTLESS_USER, enabled=True, nopass=True, keys=["*"], categories=["+@all", "-@scripting"])
    worker: Final = _worker(redis_server, _SCRIPTLESS_USER)
    await _succeed(worker, "first", 1.0, sync_mode)
    await _succeed(worker, "second", 2.0, sync_mode)

    await _succeed(_worker(redis_server), "third", 3.0, sync_mode)

    assert await _shared_samples(redis_server, "latency_normalized") == {
        "first": [1.0],
        "second": [2.0],
        "third": [3.0],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    ["ERR unknown command 'EVALSHA'", "ERR command eval not supported for normal user"],
    ids=["unknown-command", "not-supported"],
)
async def test_a_redis_whose_reply_refuses_the_script_still_gets_the_workers_map(
    redis_server: OwnedRedis, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    worker: Final = _worker(redis_server)
    redis_cache: Final = worker.router_cache.redis_cache
    assert redis_cache is not None

    def refused(script: str) -> Callable[[Sequence[str], Sequence[str | int]], Awaitable[object]]:
        async def merged(keys: Sequence[str], args: Sequence[str | int]) -> object:
            raise ResponseError(refusal)

        return merged

    monkeypatch.setattr(redis_cache, "async_register_script", refused)
    await _succeed(worker, "ours", 2.0)

    assert await _shared_samples(redis_server, "latency_normalized") == {"ours": [2.0]}


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_samples_saved_by_an_older_version_survive_the_first_merge(
    redis_server: OwnedRedis, sync_mode: bool
) -> None:
    with Redis(host=redis_server.host, port=redis_server.port) as client:
        client.set(_LATENCY_KEY, str({"saved": {"latency_normalized": [3.0]}, "both": {"latency_normalized": [4.0]}}))
    worker: Final = _worker(redis_server)
    await _succeed(worker, "both", 1.0, sync_mode)
    await _succeed(worker, "both", 2.0, sync_mode)

    assert await _shared_samples(redis_server, "latency_normalized") == {"saved": [3.0], "both": [4.0, 1.0, 2.0]}


@pytest.mark.asyncio
async def test_a_late_reply_does_not_hide_a_newer_sample(
    redis_server: OwnedRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker: Final = _worker(redis_server)
    redis_cache: Final = worker.router_cache.redis_cache
    assert redis_cache is not None
    merge: Final = redis_cache.async_register_script
    first_merged: Final = asyncio.Event()
    second_adopted: Final = asyncio.Event()
    calls: Final = iter((True, False))

    def held_back(script: str) -> Callable[[Sequence[str], Sequence[str | int]], Awaitable[object]]:
        run: Final = merge(script)

        async def merged(keys: Sequence[str], args: Sequence[str | int]) -> object:
            reply: Final = await run(keys, args)
            if next(calls):
                first_merged.set()
                await second_adopted.wait()
            return reply

        return merged

    monkeypatch.setattr(redis_cache, "async_register_script", held_back)
    first: Final = asyncio.create_task(_succeed(worker, "both", 1.0))
    await asyncio.wait_for(first_merged.wait(), 5)
    await _succeed(worker, "both", 2.0)
    second_adopted.set()
    await first

    local: Final = await worker.router_cache.async_get_cache(_LATENCY_KEY, local_only=True)
    assert local["both"]["latency_normalized"] == [1.0, 2.0]


@pytest.mark.asyncio
async def test_a_worker_retrying_with_a_stale_older_version_map_keeps_what_was_merged_since(
    redis_server: OwnedRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    with Redis(host=redis_server.host, port=redis_server.port) as client:
        client.set(_LATENCY_KEY, "{'saved': {'latency_normalized': [1.5]}}")
    worker: Final = _worker(redis_server)
    redis_cache: Final = worker.router_cache.redis_cache
    assert redis_cache is not None
    read: Final = redis_cache.async_get_cache

    async def read_then_overtaken(key: str) -> object:
        stale: Final = await read(key)
        await _succeed(_worker(redis_server), "theirs", 1.0)
        return stale

    monkeypatch.setattr(redis_cache, "async_get_cache", read_then_overtaken)
    await _succeed(worker, "ours", 2.0)

    assert await _shared_samples(redis_server, "latency_normalized") == {
        "saved": [1.5],
        "theirs": [1.0],
        "ours": [2.0],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lost_as",
    [TimeoutError(), ResponseError("BUSY Redis is busy running a script")],
    ids=["timeout", "redis-error-reply"],
)
async def test_a_merge_whose_reply_is_lost_keeps_what_other_workers_shared(
    redis_server: OwnedRedis, monkeypatch: pytest.MonkeyPatch, lost_as: Exception
) -> None:
    await _succeed(_worker(redis_server), "theirs", 1.0)
    worker: Final = _worker(redis_server)
    redis_cache: Final = worker.router_cache.redis_cache
    assert redis_cache is not None
    merge: Final = redis_cache.async_register_script

    def reply_lost(script: str) -> Callable[[Sequence[str], Sequence[str | int]], Awaitable[object]]:
        run: Final = merge(script)

        async def merged(keys: Sequence[str], args: Sequence[str | int]) -> object:
            await run(keys, args)
            raise lost_as

        return merged

    monkeypatch.setattr(redis_cache, "async_register_script", reply_lost)
    await _succeed(worker, "ours", 2.0)

    assert await _shared_samples(redis_server, "latency_normalized") == {"theirs": [1.0], "ours": [2.0]}


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_saved_map_nothing_can_read_is_replaced(redis_server: OwnedRedis, sync_mode: bool) -> None:
    with Redis(host=redis_server.host, port=redis_server.port) as client:
        client.set(_LATENCY_KEY, str({"saved": {"latency_normalized": [float("nan")]}}))
    await _succeed(_worker(redis_server), "new", 1.0, sync_mode)
    await _succeed(_worker(redis_server), "new", 2.0, sync_mode)

    assert await _shared_samples(redis_server, "latency_normalized") == {"new": [1.0, 2.0]}


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_saved_sample_that_is_not_a_number_does_not_stop_new_samples(
    redis_server: OwnedRedis, sync_mode: bool
) -> None:
    with Redis(host=redis_server.host, port=redis_server.port) as client:
        client.set(_LATENCY_KEY, '{"saved": {"latency_normalized": [NaN, 1.5]}}')
    await _succeed(_worker(redis_server), "new", 1.0, sync_mode)
    await _succeed(_worker(redis_server), "new", 2.0, sync_mode)

    assert await _shared_samples(redis_server, "latency_normalized") == {"saved": [1.5], "new": [1.0, 2.0]}


async def _pick(
    worker: LowestLatencyLoggingHandler, deployment_ids: Sequence[str], sync_mode: bool
) -> tuple[str, Mapping[str, object]]:
    request: Final[dict[str, object]] = {"metadata": {}}
    deployments: Final = [_deployment(deployment_id) for deployment_id in deployment_ids]
    picked: Final = (
        await asyncio.to_thread(worker.get_available_deployments, _GROUP, deployments, request_kwargs=request)
        if sync_mode
        else await worker.async_get_available_deployments(_GROUP, deployments, request_kwargs=request)
    )
    deployment_id: Final = picked["model_info"]["id"]
    call: Final = _call(deployment_id)["litellm_params"]
    return deployment_id, {
        "litellm_params": {**call, "metadata": {**request["metadata"], **call["metadata"]}},
        "litellm_call_id": f"call-{uuid.uuid4().hex}",
    }


async def _start(
    worker: LowestLatencyLoggingHandler, call: Mapping[str, object], sync_mode: bool, server: OwnedRedis, running: int
) -> None:
    """Start ``call`` as a sync caller does, on a thread without an event loop, or on the loop itself, and
    wait until the server counts ``running`` calls."""
    if sync_mode:
        await asyncio.to_thread(worker.log_pre_api_call, "stub", [], call)
    else:
        worker.log_pre_api_call("stub", [], call)
    counts: Final = redis.Redis(host="127.0.0.1", port=server.port, decode_responses=True)
    async with asyncio.timeout(5):
        while sum(int(counts.get(key) or 0) for key in counts.scan_iter("*_request_count:*")) != running:
            await asyncio.sleep(0.01)


async def _finish(
    worker: LowestLatencyLoggingHandler, call: Mapping[str, object], seconds: float, sync_mode: bool
) -> None:
    if sync_mode:
        await asyncio.to_thread(worker.log_success_event, call, litellm.EmbeddingResponse(), 0.0, seconds)
    else:
        await worker.async_log_success_event(call, litellm.EmbeddingResponse(), 0.0, seconds)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_request_running_on_another_worker_makes_its_deployment_busy_here(
    redis_server: OwnedRedis, sync_mode: bool
) -> None:
    calling: Final = _worker(redis_server)
    picking: Final = _worker(redis_server)
    await _succeed(calling, "fast", 1.0, sync_mode)
    await _succeed(picking, "slow", 1.5, sync_mode)
    running: Final = {**_call("fast"), "litellm_call_id": "running"}
    await _start(calling, running, sync_mode, redis_server, running=1)

    assert (await _pick(picking, ["fast", "slow"], sync_mode))[0] == "slow"

    await _finish(calling, running, 1.0, sync_mode)

    assert (await _pick(picking, ["fast", "slow"], sync_mode))[0] == "fast"


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_the_load_one_worker_timed_a_deployment_under_counts_on_every_worker(
    redis_server: OwnedRedis, sync_mode: bool
) -> None:
    timing: Final = _worker(redis_server)
    picking: Final = _worker(redis_server)
    await _succeed(timing, "slowest", 100.0, sync_mode)
    await _succeed(timing, "slower", 2.0, sync_mode)
    for index in range(4):
        steady = {**_call("fast"), "litellm_call_id": f"steady-{index}"}
        await _start(picking, steady, sync_mode, redis_server, running=index + 1)
    for _ in range(timing.routing_args.max_latency_list_size):
        await _succeed(timing, "fast", 1.0, sync_mode)
        picked, timed = await _pick(timing, ["fast", "slowest"], sync_mode)
        assert picked == "fast"
        await _start(timing, timed, sync_mode, redis_server, running=5)
        await _finish(timing, timed, 1.0, sync_mode)
    await _succeed(picking, "slower", 2.0, sync_mode)

    assert (await _pick(picking, ["fast", "slower"], sync_mode))[0] == "fast"
