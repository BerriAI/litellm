import asyncio
import json
import shutil
import subprocess
import threading
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import eventually
from integration._support.ports import allocate_port
from integration._support.process import stop_child
from integration._support.redis_process import OwnedRedis, owned_redis
from integration._support.wire import Reply, Request, wire_server
from redis import Redis

import litellm
from litellm import Router
from litellm.caching.redis_cache import RedisCache
from litellm.caching.redis_cluster_cache import RedisClusterCache
from litellm.router_strategy.least_busy_picks import Candidate, RedisPicks

pytestmark = pytest.mark.timeout(240)

_HOST: Final = "127.0.0.1"
_ROUNDS: Final = 10
_IDLE: Final = (Candidate("a", 0, 0), Candidate("b", 0, 0))
_REPLY: Final = json.dumps(
    {
        "id": "shared-pick",
        "object": "chat.completion",
        "created": 1,
        "model": "shared-pick",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }
).encode()


@pytest.fixture(autouse=True)
def own_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test's routers register their least-busy handler on litellm's global lists, which would
    otherwise keep counting the next test's calls against a Redis that has stopped."""
    for name in (
        "callbacks",
        "input_callback",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        monkeypatch.setattr(litellm, name, [])


@pytest.fixture
def redis_server(tmp_path: Path) -> Iterator[OwnedRedis]:
    with owned_redis(tmp_path) as server:
        yield server


@pytest.fixture
def cluster_port(tmp_path: Path) -> Iterator[int]:
    """A one-node Redis Cluster holding every slot, which refuses a script whose keys sit in two slots."""
    binary: Final = shutil.which("redis-server")
    assert binary is not None, "redis-server must be on PATH to start the owned cluster node"
    port: Final = allocate_port()
    with (tmp_path / "redis-cluster-node.log").open("w") as log:
        process: Final = subprocess.Popen(
            (
                binary,
                "--bind",
                _HOST,
                "--port",
                str(port),
                "--cluster-enabled",
                "yes",
                "--cluster-port",
                str(allocate_port()),
                "--cluster-config-file",
                str(tmp_path / "nodes.conf"),
                "--dir",
                str(tmp_path),
                "--save",
                "",
                "--appendonly",
                "no",
            ),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with Redis(host=_HOST, port=port, socket_timeout=5, socket_connect_timeout=1) as admin:
                eventually(lambda: _answers(admin), bool)
                admin.execute_command("CLUSTER", "ADDSLOTS", *range(16384))
                eventually(lambda: admin.cluster("INFO")["cluster_state"], lambda state: state == "ok")
                yield port
        finally:
            stop_child(process, grace_seconds=5)


def _answers(admin: Redis) -> bool:
    try:
        return bool(admin.ping())
    except Exception:
        return False


def _picks(server: OwnedRedis, ttl_ms: int = 30_000) -> RedisPicks:
    return RedisPicks(RedisCache(host=server.host, port=server.port), ttl_ms=ttl_ms)


def _key() -> str:
    return f"least-busy-picks-{uuid.uuid4().hex}"


def _token() -> str:
    return uuid.uuid4().hex


def test_a_pick_takes_the_candidate_with_the_least_in_flight_and_reserved_load(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server)
    key: Final = _key()
    counters: Final = tuple(f"{key}-count-{name}" for name in "abc")
    with Redis(host=redis_server.host, port=redis_server.port) as redis:
        redis.set(counters[0], 3)
        redis.set(counters[2], 1)
    candidates: Final = (Candidate("a", 0, 0), Candidate("b", 0, 1), Candidate("c", 0, 0))
    picks.pick(key, (Candidate("b", 0, 0),), (), _token())

    assert picks.pick(key, candidates, counters, _token()) == 2
    assert picks.pick(key, candidates, counters, _token()) == 1
    assert picks.pick(key, (*candidates[:2], Candidate("c", 4, 0)), counters, "") == 0


def test_a_lookup_reserves_nothing_and_a_reservation_keeps_its_key_no_longer_than_its_ttl(
    redis_server: OwnedRedis,
) -> None:
    picks: Final = _picks(redis_server, ttl_ms=30_000)
    key: Final = _key()

    assert picks.pick(key, _IDLE, (), "") == 0
    assert picks.pick(key, _IDLE, (), "") == 0

    assert picks.pick(key, _IDLE, (), _token()) == 0
    with Redis(host=redis_server.host, port=redis_server.port) as redis:
        assert 0 < int(redis.pttl(key)) <= 30_000
    assert picks.pick(key, _IDLE, (), "") == 1


def test_a_reservation_lapses_after_its_ttl(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server, ttl_ms=300)
    key: Final = _key()
    picks.pick(key, _IDLE, (), _token())

    assert picks.pick(key, _IDLE, (), "") == 1
    assert eventually(lambda: picks.pick(key, _IDLE, (), ""), lambda index: index == 0) == 0


def test_releasing_a_reservation_frees_its_candidate(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server)
    key: Final = _key()
    token: Final = _token()
    assert picks.pick(key, _IDLE, (), token) == 0

    picks.release(key, f"{token}:a")

    assert picks.pick(key, _IDLE, (), "") == 0


async def test_the_async_pick_and_release_behave_the_same_way(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server)
    key: Final = _key()
    counters: Final = (f"{key}-count-a", f"{key}-count-b")
    await picks.redis.async_increment_with_floor(counters[0], 1, 600)
    token: Final = _token()

    assert await picks.async_pick(key, _IDLE, counters, "") == 1
    assert await picks.async_pick(key, _IDLE, counters, token) == 1
    assert await picks.async_pick(key, _IDLE, counters, "") == 0

    await picks.async_release(key, f"{token}:b")

    assert await picks.async_pick(key, _IDLE, counters, "") == 1


def test_on_a_cluster_a_pick_counts_counters_in_other_slots_and_a_released_pick_lingers_its_grace(
    cluster_port: int,
) -> None:
    picks: Final = RedisPicks(
        RedisClusterCache(startup_nodes=[{"host": _HOST, "port": cluster_port}]), released_grace_ms=500
    )
    key: Final = _key()
    counters: Final = (f"{key}-count-a", f"{key}-count-b")
    picks.redis.increment_with_floor(counters[0], 1, 600)
    token: Final = _token()

    assert picks.pick(key, _IDLE, counters, "") == 1
    assert picks.pick(key, _IDLE, (), token) == 0
    picks.release(key, f"{token}:a")
    assert picks.pick(key, _IDLE, (), "") == 1
    assert eventually(lambda: picks.pick(key, _IDLE, (), ""), lambda index: index == 0) == 0


def _held_until_both_arrive(arrived: threading.Barrier) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        arrived.wait()
        return Reply(body=_REPLY)

    return respond


def _router(group: str, deployment_ids: tuple[str, ...], api_base: str, redis: dict[str, object]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {"model": "openai/shared-pick", "api_key": "synthetic-key", "api_base": api_base},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in deployment_ids
        ],
        routing_strategy="least-busy",
        num_retries=0,
        disable_cooldowns=True,
        **redis,
    )


def _settled(redis: Redis, group: str) -> bool:
    in_flight: Final = sum(int(redis.get(key) or 0) for key in redis.scan_iter(f"{group}_request_count:*"))
    seconds, microseconds = redis.time()
    live_picks: Final = redis.zcount(f"least_busy_picks:{group}", f"({seconds * 1000 + microseconds // 1000}", "+inf")
    return in_flight == 0 and int(live_picks) == 0


async def _bursts(routers: tuple[Router, ...], redis: Redis, group: str) -> tuple[Counter[str], ...]:
    async def burst() -> Counter[str]:
        answered: Final = await asyncio.gather(
            *(router.acompletion(model=group, messages=[{"role": "user", "content": "Say ok"}]) for router in routers)
        )
        await asyncio.to_thread(eventually, lambda: _settled(redis, group), bool)
        return Counter(response._hidden_params["model_id"] for response in answered)

    return tuple([await burst() for _ in range(_ROUNDS)])


async def _split_by_two_routers(redis_settings: dict[str, object], redis: Redis) -> tuple[Counter[str], ...]:
    group: Final = f"least-busy-shared-{uuid.uuid4().hex[:8]}"
    deployment_ids: Final = (f"{group}-a", f"{group}-b")
    with wire_server(_held_until_both_arrive(threading.Barrier(2, timeout=60))) as upstream:
        routers: Final = tuple(_router(group, deployment_ids, upstream.url + "/v1", redis_settings) for _ in range(2))
        return await _bursts(routers, redis, group)


async def test_two_routers_sharing_redis_split_every_burst_across_idle_deployments(
    redis_server: OwnedRedis,
) -> None:
    with Redis(host=redis_server.host, port=redis_server.port) as redis:
        splits: Final = await _split_by_two_routers(
            {"redis_host": redis_server.host, "redis_port": redis_server.port}, redis
        )

    assert all(sorted(split.values()) == [1, 1] for split in splits), splits


async def test_two_routers_sharing_a_redis_cluster_split_every_burst_across_idle_deployments(
    cluster_port: int,
) -> None:
    with Redis(host=_HOST, port=cluster_port) as redis:
        splits: Final = await _split_by_two_routers(
            {
                "redis_host": _HOST,
                "redis_port": cluster_port,
                "cache_kwargs": {"startup_nodes": [{"host": _HOST, "port": cluster_port}]},
            },
            redis,
        )

    assert all(sorted(split.values()) == [1, 1] for split in splits), splits
