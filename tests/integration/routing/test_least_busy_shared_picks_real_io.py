import asyncio
import json
import re
import shutil
import subprocess
import threading
import uuid
import zlib
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import eventually
from integration._support.ports import allocate_port
from integration._support.process import stop_child
from integration._support.redis_process import OwnedRedis, owned_redis
from integration._support.wire import Reply, Request, wire_server
from redis import Redis
from redis.crc import key_slot
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import OutOfMemoryError, ReadOnlyError, ResponseError

import litellm
from litellm import Router
from litellm.caching.caching import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.caching.redis_cluster_cache import RedisClusterCache
from litellm.router_strategy.least_busy import LeastBusyLoggingHandler
from litellm.router_strategy.least_busy_picks import Candidate, RedisPicks, SharedCounts, picks_key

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


def _token() -> str:
    return uuid.uuid4().hex


def _counters(names: str) -> tuple[str, ...]:
    return tuple(f"least-busy-count-{name}" for name in names)


def test_a_pick_takes_the_candidate_with_the_least_in_flight_and_reserved_load(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server)
    counters: Final = _counters("abc")
    with Redis(host=redis_server.host, port=redis_server.port) as redis:
        redis.set(counters[0], 3)
        redis.set(counters[2], 1)
    candidates: Final = (Candidate("a", 0, 0), Candidate("b", 0, 1), Candidate("c", 0, 0))
    picks.pick((Candidate("b", 0, 0),), (), _token())

    assert picks.pick(candidates, counters, _token()) == 2
    assert picks.pick(candidates, counters, _token()) == 1
    assert picks.pick((*candidates[:2], Candidate("c", 4, 0)), counters, "") == 0


def test_a_deployment_listed_twice_counts_its_picks_on_both_copies(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server)
    listed_twice: Final = (Candidate("p", 0, 0), Candidate("p", 0, 0), Candidate("q", 0, 0))

    assert [picks.pick(listed_twice, (), _token()) for _ in range(3)] == [0, 2, 0]


def test_a_lookup_reserves_nothing_and_a_reservation_keeps_its_key_no_longer_than_its_ttl(
    redis_server: OwnedRedis,
) -> None:
    picks: Final = _picks(redis_server, ttl_ms=30_000)

    assert picks.pick(_IDLE, (), "") == 0
    assert picks.pick(_IDLE, (), "") == 0

    assert picks.pick(_IDLE, (), _token()) == 0
    with Redis(host=redis_server.host, port=redis_server.port) as redis:
        assert 0 < int(redis.pttl(picks_key("a"))) <= 30_000
    assert picks.pick(_IDLE, (), "") == 1


def test_a_reservation_lapses_after_its_ttl(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server, ttl_ms=300)
    picks.pick(_IDLE, (), _token())

    assert picks.pick(_IDLE, (), "") == 1
    assert eventually(lambda: picks.pick(_IDLE, (), ""), lambda index: index == 0) == 0


def _out_of_memory(redis: Redis) -> None:
    redis.set("filler", "x" * 1_000_000)
    redis.config_set("maxmemory", int(redis.info("memory")["used_memory"]) - 100_000)


def _a_replica(redis: Redis) -> None:
    redis.execute_command("REPLICAOF", _HOST, str(allocate_port()))


def _too_few_replicas(redis: Redis) -> None:
    redis.config_set("min-replicas-to-write", 1)


@pytest.mark.parametrize("refuse_writes", [_out_of_memory, _a_replica, _too_few_replicas])
async def test_a_pick_while_redis_refuses_writes_answers_with_the_shared_counts_and_reserves_nothing(
    redis_server: OwnedRedis, refuse_writes: Callable[[Redis], None]
) -> None:
    picks: Final = _picks(redis_server)
    counters: Final = _counters("ab")
    with Redis(host=redis_server.host, port=redis_server.port) as redis:
        redis.set(counters[0], 5)
        refuse_writes(redis)

        assert picks.pick(_IDLE, counters, _token()) == SharedCounts((5, 0))
        assert await picks.async_pick(_IDLE, counters, _token()) == SharedCounts((5, 0))
        assert redis.zcard(picks_key("a")) + redis.zcard(picks_key("b")) == 0


def test_releasing_a_reservation_frees_its_candidate(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server)
    token: Final = _token()
    assert picks.pick(_IDLE, (), token) == 0

    picks.release(("a",), token)

    assert picks.pick(_IDLE, (), "") == 0


def test_releasing_an_unanswered_pick_from_every_candidate_frees_whichever_held_it(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server)
    token: Final = _token()
    candidates: Final = (Candidate("a", 0, 0), Candidate("b", 0, 0), Candidate("c", 0, 0))
    picks.pick(candidates[:2], (), _token())
    assert picks.pick(candidates, (), token) == 1

    picks.release(("a", "b", "c"), token)

    assert picks.pick(candidates[1:], (), "") == 0


def test_starting_a_pick_counts_its_request_once(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server)
    counters: Final = _counters("ab")
    picks.redis.increment_with_floor(counters[1], 1, 600)
    token: Final = _token()
    assert picks.pick(_IDLE, counters, token) == 0

    picks.start("a", token, counters[0], 600)

    with Redis(host=redis_server.host, port=redis_server.port) as redis:
        assert int(redis.get(counters[0]) or 0) == 1
    assert picks.pick(_IDLE, counters, "") == 0


async def test_the_async_pick_and_release_behave_the_same_way(redis_server: OwnedRedis) -> None:
    picks: Final = _picks(redis_server)
    counters: Final = _counters("ab")
    await picks.redis.async_increment_with_floor(counters[0], 1, 600)
    token: Final = _token()

    assert await picks.async_pick(_IDLE, counters, "") == 1
    assert await picks.async_pick(_IDLE, counters, token) == 1
    assert await picks.async_pick(_IDLE, counters, "") == 0

    await picks.async_release(("b",), token)

    assert await picks.async_pick(_IDLE, counters, "") == 1


def test_on_a_cluster_counters_in_other_slots_count_and_a_started_pick_counts_once(cluster_port: int) -> None:
    picks: Final = RedisPicks(RedisClusterCache(startup_nodes=[{"host": _HOST, "port": cluster_port}]))
    counters: Final = _counters("ab")
    picks.redis.increment_with_floor(counters[1], 1, 600)
    assert picks.pick(_IDLE, counters, "") == 0
    started, unstarted = _token(), _token()
    assert picks.pick(_IDLE, (), started) == 0
    assert picks.pick(_IDLE, (), unstarted) == 1

    picks.release(("b",), unstarted)
    picks.start("a", started, counters[0], 600)

    assert picks.pick(_IDLE, counters, "") == 0


class OneEndpointShardedRedis(RedisCache):
    """A sharded database behind one endpoint: it answers MGET across slots like one Redis but refuses
    a script whose keys sit in more than one slot, as Redis Software does with clustering on."""

    refusal: str = "CROSSSLOT Keys in request don't hash to the same slot"

    def run_sync_script(self, script: str, keys: Sequence[str], args: Sequence[str | int]) -> object:
        self._refuse_keys_across_slots(keys)
        return super().run_sync_script(script, keys, args)

    async def async_run_script(self, script: str, keys: Sequence[str], args: Sequence[str | int]) -> object:
        self._refuse_keys_across_slots(keys)
        return await super().async_run_script(script, keys, args)

    def _refuse_keys_across_slots(self, keys: Sequence[str]) -> None:
        if len({key_slot(key.encode()) for key in keys}) > 1:
            raise ResponseError(self.refusal)


class ProxyRefusingScriptsAcrossShards(OneEndpointShardedRedis):
    """A Redis proxy in front of several servers, which refuses such a script with an error of its own."""

    refusal = "ERR keys of a script must live on one server behind this proxy"


class ActsAfterReadingCounters(ProxyRefusingScriptsAcrossShards):
    """A worker behind a Redis proxy, during whose pick another worker acts right after the counters are read."""

    def __init__(self, counters: Sequence[str], act: Callable[[], None], *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.counters = list(counters)
        self.act = act

    def batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        counts: Final = super().batch_get_counts(key_list)
        if key_list == self.counters:
            self.act()
        return counts


def test_a_split_pick_counts_a_call_a_joined_worker_starts_after_it_reads_the_counters(
    redis_server: OwnedRedis,
) -> None:
    joined: Final = _picks(redis_server)
    counters: Final = _counters("ab")
    started: Final = _token()
    assert joined.pick(_IDLE, counters, started) == 0
    split: Final = RedisPicks(
        ActsAfterReadingCounters(
            counters,
            lambda: joined.start("a", started, counters[0], 600),
            host=redis_server.host,
            port=redis_server.port,
        )
    )

    assert split.pick(_IDLE, counters, "") == 1


def test_a_split_pick_counts_a_call_another_worker_picks_and_starts_after_it_reads_the_counters(
    redis_server: OwnedRedis,
) -> None:
    other: Final = RedisPicks(ProxyRefusingScriptsAcrossShards(host=redis_server.host, port=redis_server.port))
    counters: Final = _counters("ab")
    token: Final = _token()

    def picks_and_starts_a() -> None:
        assert other.pick(_IDLE, counters, token) == 0
        other.start("a", token, counters[0], 600)

    split: Final = RedisPicks(
        ActsAfterReadingCounters(counters, picks_and_starts_a, host=redis_server.host, port=redis_server.port)
    )

    assert split.pick(_IDLE, counters, "") == 1


class FirstKeyRoutingProxy(RedisCache):
    """A Redis proxy over two servers, as twemproxy is: each key's command goes to the server that key hashes to,
    and a whole script sent with EVAL to its first key's server, with no check that its other keys live there.
    Like twemproxy it closes the connection on SCRIPT LOAD, which a script run by its SHA needs."""

    def __init__(
        self, servers: tuple[RedisCache, RedisCache], *args: object, hash_tags: bool = False, **kwargs: object
    ) -> None:
        super().__init__(*args, **kwargs)
        self.servers = servers
        self.hash_tags = hash_tags

    def server_of(self, key: str) -> RedisCache:
        tag: Final = re.search(r"\{([^}]+)\}", key) if self.hash_tags else None
        return self.servers[zlib.crc32((key if tag is None else tag.group(1)).encode()) % 2]

    def increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        return self.server_of(key).increment_with_floor(key, value, ttl)

    def set_present(self, keys: Sequence[str], ttl: int) -> None:
        for key in keys:
            self.server_of(key).set_present((key,), ttl)

    def batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        return tuple(self.server_of(key).batch_get_counts([key])[0] for key in key_list)

    def run_sync_script(self, script: str, keys: Sequence[str], args: Sequence[str | int]) -> object:
        return self.server_of(keys[0]).run_sync_script(script, keys, args)

    async def async_increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        return await self.server_of(key).async_increment_with_floor(key, value, ttl)

    async def async_batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        return tuple([(await self.server_of(key).async_batch_get_counts([key]))[0] for key in key_list])

    async def async_run_script(self, script: str, keys: Sequence[str], args: Sequence[str | int]) -> object:
        return await self.server_of(keys[0]).async_run_script(script, keys, args)

    def async_register_script(self, script: str) -> Callable[..., Awaitable[object]]:
        async def closes_the_connection(
            keys: Sequence[str], args: Sequence[str | bytes | int | float], client: object = None
        ) -> object:
            raise RedisConnectionError("Connection closed by server.")

        return closes_the_connection


@pytest.fixture
def two_servers_behind_one_proxy(tmp_path: Path) -> Iterator[FirstKeyRoutingProxy]:
    with _two_servers_behind_one_proxy(tmp_path, hash_tags=False) as proxy:
        yield proxy


@pytest.fixture
def two_servers_behind_a_proxy_honoring_hash_tags(tmp_path: Path) -> Iterator[FirstKeyRoutingProxy]:
    with _two_servers_behind_one_proxy(tmp_path, hash_tags=True) as proxy:
        yield proxy


@contextmanager
def _two_servers_behind_one_proxy(tmp_path: Path, hash_tags: bool) -> Iterator[FirstKeyRoutingProxy]:
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    with owned_redis(tmp_path / "first") as first, owned_redis(tmp_path / "second") as second:
        servers: Final = (
            RedisCache(host=first.host, port=first.port),
            RedisCache(host=second.host, port=second.port),
        )
        yield FirstKeyRoutingProxy(servers, host=first.host, port=first.port, hash_tags=hash_tags)


async def test_behind_a_proxy_that_honors_hash_tags_workers_share_their_picks(
    two_servers_behind_a_proxy_honoring_hash_tags: FirstKeyRoutingProxy,
) -> None:
    proxy: Final = two_servers_behind_a_proxy_honoring_hash_tags
    counters: Final = _counters("ab")

    assert RedisPicks(proxy).pick(_IDLE, counters, _token()) == 0
    assert await RedisPicks(proxy).async_pick(_IDLE, counters, _token()) == 1


async def test_behind_a_proxy_that_spreads_keys_a_worker_picks_from_the_shared_counts_and_holds_its_own_picks(
    two_servers_behind_one_proxy: FirstKeyRoutingProxy,
) -> None:
    other: Final = _worker(two_servers_behind_one_proxy)
    worker: Final = _worker(two_servers_behind_one_proxy)
    other.log_pre_api_call(model="m", messages=[], kwargs=_started("dep-a", "busy-0"))
    other.log_pre_api_call(model="m", messages=[], kwargs=_started("dep-a", "busy-1"))

    picks: Final = [
        await worker.async_get_available_deployments(_GROUP, _DEPLOYMENTS, reserve=True, call_id=f"pick-{index}")
        for index in range(3)
    ]

    assert [pick["model_info"]["id"] for pick in picks if pick is not None] == ["dep-b", "dep-b", "dep-a"]


async def test_behind_a_proxy_over_one_server_an_async_pick_reserves_in_one_call(redis_server: OwnedRedis) -> None:
    server: Final = RedisCache(host=redis_server.host, port=redis_server.port)
    picks: Final = RedisPicks(FirstKeyRoutingProxy((server, server), host=redis_server.host, port=redis_server.port))
    counters: Final = _counters("ab")

    assert await picks.async_pick(_IDLE, counters, _token()) == 0
    assert await picks.async_pick(_IDLE, counters, "") == 1


async def test_behind_a_proxy_that_spreads_keys_a_pick_answers_with_every_counter_and_reserves_nothing(
    two_servers_behind_one_proxy: FirstKeyRoutingProxy, caplog: pytest.LogCaptureFixture
) -> None:
    proxy: Final = two_servers_behind_one_proxy
    busy: Final = next(
        key
        for key in (f"least-busy-count-a-{index}" for index in range(64))
        if proxy.server_of(key) is not proxy.server_of(picks_key("a"))
    )
    await proxy.async_increment_with_floor(busy, 3, 600)

    assert RedisPicks(proxy).pick(_IDLE, (busy, "least-busy-count-b"), _token()) == SharedCounts((3, 0))
    assert await RedisPicks(proxy).async_pick(_IDLE, (busy, "least-busy-count-b"), _token()) == SharedCounts((3, 0))
    assert sum(int(server.redis_client.exists(picks_key("a"), picks_key("b"))) for server in proxy.servers) == 0
    assert [record.message for record in caplog.records if "hash_tag" in record.message] != []


class AnswersEveryScriptWithAnError(RedisCache):
    """twemproxy in front of servers out of memory, which answers every script with ``ERR Invalid argument``
    while plain reads still work."""

    def run_sync_script(self, script: str, keys: Sequence[str], args: Sequence[str | int]) -> object:
        raise ResponseError("Invalid argument")

    async def async_run_script(self, script: str, keys: Sequence[str], args: Sequence[str | int]) -> object:
        raise ResponseError("Invalid argument")


async def test_a_pick_redis_answers_with_an_error_answers_with_the_shared_counts(redis_server: OwnedRedis) -> None:
    redis: Final = AnswersEveryScriptWithAnError(host=redis_server.host, port=redis_server.port)
    counters: Final = _counters("ab")
    await redis.async_increment_with_floor(counters[0], 5, 600)

    assert RedisPicks(redis).pick(_IDLE, counters, _token()) == SharedCounts((5, 0))
    assert await RedisPicks(redis).async_pick(_IDLE, counters, _token()) == SharedCounts((5, 0))


class RefusesOneScript(RedisCache):
    """Answers one script, the first unless ``refused_script`` names another, with an error reply, then serves as
    usual."""

    def __init__(self, refusal: ResponseError, *args: object, refused_script: int = 0, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.refusal = refusal
        self.refused_script = refused_script
        self.keys_per_script: list[int] = []

    def run_sync_script(self, script: str, keys: Sequence[str], args: Sequence[str | int]) -> object:
        self.keys_per_script.append(len(keys))
        if len(self.keys_per_script) == self.refused_script + 1:
            raise self.refusal
        return super().run_sync_script(script, keys, args)


class CountsScripts(RedisCache):
    """Records how many keys each script names, and holds each script a moment so concurrent picks overlap."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.keys_per_script: list[int] = []

    async def async_run_script(self, script: str, keys: Sequence[str], args: Sequence[str | int]) -> object:
        self.keys_per_script.append(len(keys))
        await asyncio.sleep(0.05)
        return await super().async_run_script(script, keys, args)


async def test_concurrent_first_picks_share_one_probe(redis_server: OwnedRedis) -> None:
    redis: Final = CountsScripts(host=redis_server.host, port=redis_server.port)
    picks: Final = RedisPicks(redis)
    counters: Final = _counters("ab")

    picked: Final = await asyncio.gather(*(picks.async_pick(_IDLE, counters, _token()) for _ in range(8)))

    assert sorted(picked) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert redis.keys_per_script.count(16) == 1


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_a_refused_script_splits_picks_only_until_the_store_tries_one_call_again(
    redis_server: OwnedRedis,
) -> None:
    redis: Final = RefusesOneScript(
        ResponseError(ProxyRefusingScriptsAcrossShards.refusal), host=redis_server.host, port=redis_server.port
    )
    clock: Final = _Clock()
    picks: Final = RedisPicks(redis, rejoin_after=60.0, clock=clock)
    counters: Final = _counters("ab")

    picks.pick(_IDLE, counters, "")
    picks.pick(_IDLE, counters, "")
    clock.now = 61.0
    picks.pick(_IDLE, counters, "")

    assert redis.keys_per_script == [16, 4, 4, 16, 4]


@pytest.mark.parametrize(
    "refusal",
    [
        OutOfMemoryError("command not allowed when used memory > 'maxmemory'."),
        ResponseError("BUSY Redis is busy running a script. You can only call SCRIPT KILL or SHUTDOWN NOSCRIPT."),
        ResponseError(
            "Error running script (call to f_bbf62851afdac4f76d00340c0767975f4d848d88): @user_script:1: "
            "@user_script: 1: -OOM command not allowed when used memory > 'maxmemory'."
        ),
        ResponseError(
            "Error running script (call to f_bbf62851afdac4f76d00340c0767975f4d848d88): @user_script:1: "
            "@user_script: 1: -READONLY You can't write against a read only replica."
        ),
        ReadOnlyError("You can't write against a read only replica."),
        ReadOnlyError("You can't write against a read only slave."),
        ResponseError("LOADING Redis is loading the dataset in memory"),
    ],
)
def test_a_refusal_redis_gives_every_worker_fails_the_start_without_splitting_later_picks(
    redis_server: OwnedRedis, refusal: ResponseError
) -> None:
    redis: Final = RefusesOneScript(refusal, host=redis_server.host, port=redis_server.port)
    picks: Final = RedisPicks(redis)
    counters: Final = _counters("ab")

    with pytest.raises(type(refusal)):
        picks.start("a", "token", counters[0], 60)
    picks.pick(_IDLE, counters, "")

    assert redis.keys_per_script == [2, 16, 4]


@pytest.mark.parametrize("wording", ["replica", "slave"])
def test_a_pick_a_read_only_replica_refuses_answers_with_the_shared_counts_and_keeps_the_one_call_pick(
    redis_server: OwnedRedis, wording: str
) -> None:
    redis: Final = RefusesOneScript(
        ReadOnlyError(f"You can't write against a read only {wording}."),
        host=redis_server.host,
        port=redis_server.port,
        refused_script=1,
    )
    picks: Final = RedisPicks(redis)
    counters: Final = _counters("ab")
    redis.increment_with_floor(counters[0], 5, 600)

    assert picks.pick(_IDLE, counters, _token()) == SharedCounts((5, 0))
    picks.pick(_IDLE, counters, "")

    assert redis.keys_per_script == [16, 4, 4]


def _worker(redis: RedisCache) -> LeastBusyLoggingHandler:
    return LeastBusyLoggingHandler(router_cache=DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis))


_GROUP: Final = "least-busy-sharded"
_DEPLOYMENTS: Final = ({"model_info": {"id": "dep-a"}}, {"model_info": {"id": "dep-b"}})


def _started(deployment_id: str, call_id: str) -> dict[str, object]:
    return {
        "litellm_params": {"metadata": {"model_group": _GROUP}, "model_info": {"id": deployment_id}},
        "litellm_call_id": call_id,
    }


@pytest.mark.parametrize("server", [OneEndpointShardedRedis, ProxyRefusingScriptsAcrossShards])
async def test_a_sharded_server_behind_one_endpoint_still_spreads_picks_and_counts_started_calls(
    redis_server: OwnedRedis, server: type[OneEndpointShardedRedis]
) -> None:
    redis: Final = server(host=redis_server.host, port=redis_server.port)
    workers: Final = tuple(_worker(redis) for _ in range(4))

    picks: Final = [
        await worker.async_get_available_deployments(_GROUP, _DEPLOYMENTS, reserve=True, call_id=f"call-{index}")
        for index, worker in enumerate(workers)
    ]
    assert [pick["model_info"]["id"] for pick in picks] == ["dep-a", "dep-b", "dep-a", "dep-b"]

    workers[0].log_pre_api_call(model="m", messages=[], kwargs=_started("dep-a", "call-0"))
    for index, worker in enumerate(workers[1:], 1):
        await worker.async_log_failure_event(
            _started(str(picks[index]["model_info"]["id"]), f"call-{index}"), None, None, None
        )

    lookup: Final = _worker(redis)
    assert (
        eventually(lambda: lookup.get_available_deployments(_GROUP, _DEPLOYMENTS), lambda pick: pick is _DEPLOYMENTS[1])
        is _DEPLOYMENTS[1]
    )
    await workers[0].async_log_success_event(_started("dep-a", "call-0"), None, None, None)
    assert (
        eventually(lambda: lookup.get_available_deployments(_GROUP, _DEPLOYMENTS), lambda pick: pick is _DEPLOYMENTS[0])
        is _DEPLOYMENTS[0]
    )


def _held_until_both_arrive(arrived: threading.Barrier) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        arrived.wait()
        return Reply(body=_REPLY)

    return respond


def _router(group: str, deployment_ids: tuple[str, ...], api_base: str, redis: dict[str, object], alias: str) -> Router:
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
        model_group_alias={alias: group},
        num_retries=0,
        disable_cooldowns=True,
        **redis,
    )


def _settled(redis: Redis, group: str, deployment_ids: tuple[str, ...]) -> bool:
    in_flight: Final = sum(int(redis.get(key) or 0) for key in redis.scan_iter(f"{group}_request_count:*"))
    seconds, microseconds = redis.time()
    now_ms: Final = seconds * 1000 + microseconds // 1000
    live_picks: Final = sum(int(redis.zcount(picks_key(id_), f"({now_ms}", "+inf")) for id_ in deployment_ids)
    return in_flight == 0 and live_picks == 0


async def _split_by_two_routers(
    redis_settings: dict[str, object], redis: Redis, second_name: str = ""
) -> tuple[Counter[str], ...]:
    group: Final = f"least-busy-shared-{uuid.uuid4().hex[:8]}"
    alias: Final = f"{group}-alias"
    deployment_ids: Final = (f"{group}-a", f"{group}-b")
    names: Final = (group, alias if second_name == "alias" else group)

    async def burst(routers: tuple[Router, ...]) -> Counter[str]:
        answered: Final = await asyncio.gather(
            *(
                router.acompletion(model=name, messages=[{"role": "user", "content": "Say ok"}])
                for router, name in zip(routers, names, strict=True)
            )
        )
        await asyncio.to_thread(eventually, lambda: _settled(redis, group, deployment_ids), bool, 30)
        return Counter(response._hidden_params["model_id"] for response in answered)

    with wire_server(_held_until_both_arrive(threading.Barrier(2, timeout=60))) as upstream:
        routers: Final = tuple(
            _router(group, deployment_ids, upstream.url + "/v1", redis_settings, alias) for _ in range(2)
        )
        return tuple([await burst(routers) for _ in range(_ROUNDS)])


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


async def test_two_routers_reaching_the_same_deployments_under_two_names_split_every_burst(
    redis_server: OwnedRedis,
) -> None:
    with Redis(host=redis_server.host, port=redis_server.port) as redis:
        splits: Final = await _split_by_two_routers(
            {"redis_host": redis_server.host, "redis_port": redis_server.port}, redis, second_name="alias"
        )

    assert all(sorted(split.values()) == [1, 1] for split in splits), splits
