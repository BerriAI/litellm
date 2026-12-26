import asyncio
import gc
import sys
import time
import types
import uuid
from collections.abc import Callable, Iterator
from datetime import timedelta
from types import MappingProxyType
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from redis.asyncio.client import Pipeline
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisClusterException, ResponseError

import litellm
from litellm._logging import verbose_logger
from litellm._service_logger import ServiceLogging
from litellm.caching.redis_cache import RedisCache, RedisCircuitBreakerOpenError, RedisHealth
from litellm.redis.store_settings import RedisBreakerSettings
from litellm.rust_bridge._rust import RedisBreaker


@pytest.fixture
def redis_no_ping():
    """Patch RedisCache initialization to prevent async ping tasks from being created"""
    with patch("asyncio.get_running_loop") as mock_get_loop:
        # Either raise an exception or return a mock that will handle the task creation
        mock_get_loop.side_effect = RuntimeError("No running event loop")
        yield


@pytest.fixture
def sync_batch_redis_cache(redis_no_ping):
    with patch(  # test-quality-ok: RedisCache.__init__ builds its client eagerly, with no injection point
        "litellm._redis.get_redis_client", return_value=MagicMock()
    ) as get_client:
        cache = RedisCache(host="127.0.0.1", port=_closed_port())
        cache.redis_client.mget.side_effect = OSError("redis unavailable")
        get_client.assert_called_once()
        yield cache


@pytest.mark.parametrize(
    ("namespace", "key", "expected"),
    [
        ("litellm", "litellm_spend_update_buffer", "litellm:litellm_spend_update_buffer"),
        ("litellm", "litellm_config:param:general_settings", "litellm:litellm_config:param:general_settings"),
        ("litellm", "litellm:3997c4abcdef", "litellm:3997c4abcdef"),
        ("litellm", "spend:key:3997c4abcdef", "litellm:spend:key:3997c4abcdef"),
        (None, "litellm_spend_update_buffer", "litellm_spend_update_buffer"),
        ("", "litellm_spend_update_buffer", "litellm_spend_update_buffer"),
    ],
)
def test_check_and_fix_namespace_prefixes_keys_sharing_the_namespace_prefix(
    namespace, key, expected, monkeypatch, redis_no_ping
):
    """A key whose name merely begins with the namespace string (e.g.
    litellm_spend_update_buffer under namespace "litellm") is not namespaced
    yet and must still get the "namespace:" prefix; only a key already carrying
    the delimited prefix is left alone. Without this, spend update buffers and
    litellm_config:param:* keys reach Redis unprefixed and NOPERM under an ACL
    scoped to the namespace pattern."""
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)
    assert redis_cache.check_and_fix_namespace(key=key) == expected


@pytest.mark.parametrize("namespace", [None, "litellm"])
@pytest.mark.asyncio
async def test_async_delete_cache_applies_namespace(namespace, monkeypatch, redis_no_ping):
    """async_delete_cache must prefix keys with the namespace, matching every
    other cache operation. Without this, Redis NOPERM errors occur when an
    ACL restricts DEL to the litellm:* pattern."""
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)
    mock_redis_instance = AsyncMock()

    with patch.object(redis_cache, "init_async_client", return_value=mock_redis_instance):
        await redis_cache.async_delete_cache(key="3997c4abcdef")

    expected_key = "litellm:3997c4abcdef" if namespace else "3997c4abcdef"
    mock_redis_instance.delete.assert_awaited_once_with(expected_key)


@pytest.mark.parametrize("decode_responses", [False, True])
@pytest.mark.asyncio
async def test_async_getrange_reads_a_prefix_of_what_was_set_under_the_namespace(
    decode_responses, monkeypatch, redis_no_ping
):
    from fakeredis import FakeServer
    from fakeredis.aioredis import FakeRedis

    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache: Final = RedisCache(namespace="litellm")
    client: Final = FakeRedis(server=FakeServer(), decode_responses=decode_responses)

    with patch.object(redis_cache, "init_async_client", return_value=client):
        await redis_cache.async_set_cache("polling:1", {"status": "cancelled"}, ttl=60)

        assert await redis_cache.async_getrange("polling:1", 0, 11) == '{"status": "'
        assert await redis_cache.async_getrange("polling:never-set", 0, 11) == ""
    await client.aclose()


class _FakeRedisBefore62(FakeRedis):
    async def set(self, name: str, value: str | bytes, *args: object, get: bool = False, **kwargs: object) -> object:
        if get:
            raise ResponseError("syntax error")
        return await super().set(name, value, *args, **kwargs)


class _FakeRedisBefore62LosingTheLinkAfterEachWrite(_FakeRedisBefore62):
    async def expire(self, name: str, time: int | timedelta, *args: object, **kwargs: object) -> bool:
        raise RedisConnectionError("connection lost")


class _FakeRedisBefore62RefusingTransactionsLikeACluster(_FakeRedisBefore62):
    def pipeline(self, transaction: bool = True, shard_hint: str | None = None) -> Pipeline:
        if transaction:
            raise RedisClusterException("transaction is deprecated in cluster mode")
        return super().pipeline(transaction=False, shard_hint=shard_hint)


@pytest.mark.parametrize(
    "redis_type",
    [
        FakeRedis,
        _FakeRedisBefore62,
        _FakeRedisBefore62LosingTheLinkAfterEachWrite,
        _FakeRedisBefore62RefusingTransactionsLikeACluster,
    ],
)
@pytest.mark.parametrize("decode_responses", [False, True])
@pytest.mark.asyncio
async def test_async_set_existing_returning_previous_replaces_only_a_key_that_exists(
    redis_type: type[FakeRedis], decode_responses: bool, monkeypatch: pytest.MonkeyPatch, redis_no_ping: None
) -> None:
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache: Final = RedisCache(namespace="litellm")
    client: Final = redis_type(server=FakeServer(), decode_responses=decode_responses)

    with patch.object(redis_cache, "init_async_client", return_value=client):
        await redis_cache.async_set_cache("polling:1", "first", ttl=600)

        assert await redis_cache.async_set_existing_returning_previous("polling:1", "second", 30) == '"first"'
        assert await redis_cache.async_set_existing_returning_previous("polling:never-set", "second", 30) is None
        assert await redis_cache.async_getrange("polling:1", 0, -1) == "second"

    assert 0 < await client.ttl("litellm:polling:1") <= 30
    assert await client.exists("litellm:polling:never-set") == 0
    await client.aclose()


@pytest.mark.asyncio
async def test_async_getrange_that_cuts_a_multibyte_character_does_not_raise(monkeypatch, redis_no_ping):
    from fakeredis import FakeServer
    from fakeredis.aioredis import FakeRedis

    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache: Final = RedisCache()
    client: Final = FakeRedis(server=FakeServer())
    await client.set("polling:1", "é".encode())

    with patch.object(redis_cache, "init_async_client", return_value=client):
        assert await redis_cache.async_getrange("polling:1", 0, 0) == "�"
    await client.aclose()


@pytest.mark.parametrize("namespace", [None, "litellm"])
def test_delete_cache_applies_namespace(namespace, monkeypatch, redis_no_ping):
    """delete_cache must prefix keys with the namespace, matching every other
    cache operation."""
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)
    mock_redis_client = MagicMock()
    redis_cache.redis_client = mock_redis_client

    redis_cache.delete_cache(key="3997c4abcdef")

    expected_key = "litellm:3997c4abcdef" if namespace else "3997c4abcdef"
    mock_redis_client.delete.assert_called_once_with(expected_key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "redis_config",
    [
        pytest.param({"host": "my-fake-host"}, id="host_port"),
        pytest.param({"url": "redis://my-fake-host:6379"}, id="url"),
    ],
)
async def test_redis_client_init_with_socket_timeout(monkeypatch, redis_no_ping, redis_config):
    """socket_timeout has to reach the connection however Redis was configured.

    A url config used to drop every connection kwarg, so redis-py was left with
    socket_timeout (and socket_connect_timeout, which falls back to it) unset. A
    Redis host that drops packets instead of refusing them then blocks each caller
    indefinitely, and the circuit breaker never trips because no call ever returns.
    """
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("REDIS_HOST", raising=False)
    redis_cache = RedisCache(socket_timeout=1.0, **redis_config)
    assert redis_cache.redis_kwargs["socket_timeout"] == 1.0
    client = redis_cache.init_async_client()
    assert client is not None
    assert client.connection_pool.connection_kwargs["socket_timeout"] == 1.0


@pytest.mark.asyncio
async def test_handle_lpop_count_for_older_redis_versions(monkeypatch):
    """Test the helper method that handles LPOP with count for Redis versions < 7.0"""
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    # Create RedisCache instance
    redis_cache = RedisCache()

    # Create a mock pipeline
    mock_pipeline = AsyncMock()
    # Set up execute to return different values each time
    mock_pipeline.execute.side_effect = [
        [b"value1"],  # First execute returns first value
        [b"value2"],  # Second execute returns second value
    ]

    # Test the helper method
    result = await redis_cache.handle_lpop_count_for_older_redis_versions(pipe=mock_pipeline, key="test_key", count=2)

    # Verify results
    assert result == [b"value1", b"value2"]
    assert mock_pipeline.lpop.call_count == 2
    assert mock_pipeline.execute.call_count == 2


@pytest.mark.asyncio
async def test_async_rpush_pipeline_empty_list_returns_empty(monkeypatch, redis_no_ping):
    """Empty rpush_list should return empty list without touching Redis"""
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache()

    mock_redis_instance = AsyncMock()

    with patch.object(redis_cache, "init_async_client", return_value=mock_redis_instance):
        result = await redis_cache.async_rpush_pipeline(rpush_list=[])

    assert result == []
    mock_redis_instance.pipeline.assert_not_called()


@pytest.mark.asyncio
async def test_async_lpop_pipeline_empty_list(monkeypatch, redis_no_ping):
    """Empty lpop_list should return empty list without touching Redis"""
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache()

    mock_redis_instance = AsyncMock()

    with patch.object(redis_cache, "init_async_client", return_value=mock_redis_instance):
        result = await redis_cache.async_lpop_pipeline(lpop_list=[])

    assert result == []
    mock_redis_instance.pipeline.assert_not_called()


# LIT-3374: the namespace must be applied uniformly across every key-taking
# Redis operation, not just get/set/increment. Before the fix these paths wrote
# or read raw keys, so with a namespace configured the prefixed keys other
# operations created were silently missed.


@pytest.mark.parametrize(
    "namespace, raw_keys, expected_keys",
    [
        (None, ["{k:v}:tokens", "{k:v}:requests"], ["{k:v}:tokens", "{k:v}:requests"]),
        (
            "litellm_sandbox",
            ["{k:v}:tokens", "{k:v}:requests"],
            ["litellm_sandbox:{k:v}:tokens", "litellm_sandbox:{k:v}:requests"],
        ),
    ],
)
@pytest.mark.asyncio
async def test_async_register_script_namespaces_keys(namespace, raw_keys, expected_keys, monkeypatch, redis_no_ping):
    """The callable returned by async_register_script (used by the rate limiter
    Lua scripts, pod-lock release, and budget limiters) must namespace every key
    it is invoked with. The hash tag is preserved so cluster slotting is intact."""
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)

    registered_script = AsyncMock(return_value="ok")
    mock_redis_instance = MagicMock()
    mock_redis_instance.register_script = MagicMock(return_value=registered_script)

    with patch.object(redis_cache, "init_async_client", return_value=mock_redis_instance):
        script = redis_cache.async_register_script("return 1")
        result = await script(keys=raw_keys, args=[60])

    assert result == "ok"
    registered_script.assert_awaited_once_with(keys=tuple(expected_keys), args=[60], client=mock_redis_instance)


# LIT-3298: rate limits tripped at ~40M instead of 80M. async_register_script
# registered the Lua script once at startup and stored the object on the
# limiter, so a request running on a different event loop awaited a script bound
# to the startup loop's connection -> "got Future attached to a different loop".
# The limiter then fell back to a pipeline that reset the window TTL, so two
# minutes of tokens piled into one window. The script must instead be registered
# lazily against the calling loop's client and cached per loop.


def _script_client() -> MagicMock:
    client: Final = MagicMock()
    client.register_script = MagicMock(return_value=AsyncMock(return_value="ok"))
    return client


@pytest.mark.parametrize("namespace", [None, "litellm_sandbox"])
def test_async_register_script_binds_per_event_loop(namespace, monkeypatch):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache: Final = RedisCache(namespace=namespace)
    unique_script: Final = "return 'lit3298'"

    # Two loops kept alive at once so their ids can't be recycled into one
    # cache key. The buggy version reuses the first loop's bound object.
    loop_a: Final = asyncio.new_event_loop()
    loop_b: Final = asyncio.new_event_loop()
    clients_by_loop: Final = MappingProxyType({loop_a: _script_client(), loop_b: _script_client()})

    try:
        with patch.object(
            redis_cache,
            "init_async_client",
            side_effect=lambda: clients_by_loop[asyncio.get_running_loop()],
        ) as init_async_client:
            script: Final = redis_cache.async_register_script(unique_script)

            # Registration is deferred: no client is touched until the script runs.
            init_async_client.assert_not_called()

            result_a: Final = loop_a.run_until_complete(script(keys=["{k:v}:tokens"], args=[60]))
            result_b: Final = loop_b.run_until_complete(script(keys=["{k:v}:tokens"], args=[60]))
    finally:
        loop_a.close()
        loop_b.close()

    assert result_a == "ok"
    assert result_b == "ok"
    for client in clients_by_loop.values():
        client.register_script.assert_called_once_with(unique_script)


@pytest.mark.asyncio
async def test_async_register_script_not_shared_across_namespaces(monkeypatch, redis_no_ping):
    """Two caches with different namespaces registering the SAME script must
    each run against their own client and key prefix. A content-only executor
    cache would let the second cache reuse the first's executor and namespace."""
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    cache_a = RedisCache(namespace="ns_a")
    cache_b = RedisCache(namespace="ns_b")

    reg_a = AsyncMock(return_value="a")
    client_a = MagicMock()
    client_a.register_script = MagicMock(return_value=reg_a)
    reg_b = AsyncMock(return_value="b")
    client_b = MagicMock()
    client_b.register_script = MagicMock(return_value=reg_b)

    same_script = "return redis.call('GET', KEYS[1])"
    with (
        patch.object(cache_a, "init_async_client", return_value=client_a),
        patch.object(cache_b, "init_async_client", return_value=client_b),
    ):
        script_a = cache_a.async_register_script(same_script)
        script_b = cache_b.async_register_script(same_script)
        result_a = await script_a(keys=["k"], args=[])
        result_b = await script_b(keys=["k"], args=[])

    assert (result_a, result_b) == ("a", "b")
    reg_a.assert_awaited_once_with(keys=("ns_a:k",), args=[], client=client_a)
    reg_b.assert_awaited_once_with(keys=("ns_b:k",), args=[], client=client_b)


@pytest.mark.asyncio
async def test_async_register_script_cluster_path_uses_evalsha(monkeypatch, redis_no_ping):
    """Redis Cluster exposes script_load/evalsha rather than register_script.
    The script is loaded once and invoked via evalsha with namespaced keys."""
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace="ns")

    cluster_client = MagicMock(spec=["script_load", "evalsha"])
    cluster_client.script_load = MagicMock(return_value="sha123")
    cluster_client.evalsha = AsyncMock(return_value="cluster-ok")

    with patch.object(redis_cache, "init_async_client", return_value=cluster_client):
        script = redis_cache.async_register_script("return 'cluster'")
        result = await script(keys=["{k:v}:tokens"], args=[5, 60])

    assert result == "cluster-ok"
    cluster_client.script_load.assert_called_once_with("return 'cluster'")
    cluster_client.evalsha.assert_awaited_once_with("sha123", 1, "ns:{k:v}:tokens", 5, 60)


@pytest.mark.asyncio
async def test_async_register_script_raises_for_unsupported_client(monkeypatch, redis_no_ping):
    """A client exposing neither register_script nor script_load fails loudly
    rather than silently returning a no-op callable."""
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache()
    bad_client = MagicMock(spec=[])

    with patch.object(redis_cache, "init_async_client", return_value=bad_client):
        script = redis_cache.async_register_script("return 'x'")
        with pytest.raises(ValueError, match="does not support Lua script"):
            await script(keys=["k"], args=[1])


@pytest.mark.parametrize("namespace, expected", [(None, "k"), ("ns", "ns:k")])
@pytest.mark.asyncio
async def test_async_delete_cache_namespaces_key(namespace, expected, monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)
    mock_redis_instance = AsyncMock()
    with patch.object(redis_cache, "init_async_client", return_value=mock_redis_instance):
        await redis_cache.async_delete_cache("k")
    mock_redis_instance.delete.assert_awaited_once_with(expected)


@pytest.mark.parametrize("namespace, expected", [(None, "k"), ("ns", "ns:k")])
@pytest.mark.asyncio
async def test_delete_cache_keys_namespaces_keys(namespace, expected, monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)
    mock_redis_instance = AsyncMock()
    with patch.object(redis_cache, "init_async_client", return_value=mock_redis_instance):
        await redis_cache.delete_cache_keys(["k"])
    mock_redis_instance.delete.assert_awaited_once_with(expected)


@pytest.mark.parametrize("namespace, expected", [(None, "k"), ("ns", "ns:k")])
@pytest.mark.asyncio
async def test_async_get_ttl_namespaces_key(namespace, expected, monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)
    mock_redis_instance = AsyncMock()
    mock_redis_instance.ttl = AsyncMock(return_value=42)
    with patch.object(redis_cache, "init_async_client", return_value=mock_redis_instance):
        ttl = await redis_cache.async_get_ttl("k")
    assert ttl == 42
    mock_redis_instance.ttl.assert_awaited_once_with(expected)


@pytest.mark.parametrize("namespace, expected", [(None, "k"), ("ns", "ns:k")])
@pytest.mark.asyncio
async def test_async_lpop_namespaces_key(namespace, expected, monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)
    mock_redis_instance = AsyncMock()
    mock_redis_instance.lpop = AsyncMock(return_value=b"value")
    with patch.object(redis_cache, "init_async_client", return_value=mock_redis_instance):
        await redis_cache.async_lpop(key="k")
    mock_redis_instance.lpop.assert_awaited_once_with(expected, None)


@pytest.mark.parametrize("namespace, expected", [(None, "k"), ("ns", "ns:k")])
@pytest.mark.asyncio
async def test_async_rpush_namespaces_key(namespace, expected, monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)
    mock_redis_instance = AsyncMock()
    mock_redis_instance.rpush = AsyncMock(return_value=1)
    with patch.object(redis_cache, "init_async_client", return_value=mock_redis_instance):
        await redis_cache.async_rpush("k", ["v"])
    mock_redis_instance.rpush.assert_awaited_once_with(expected, "v")


@pytest.mark.parametrize("namespace, expected_match", [(None, "k*"), ("ns", "ns:k*")])
@pytest.mark.asyncio
async def test_async_scan_iter_namespaces_pattern(namespace, expected_match, monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)

    captured = {}

    def scan_iter(match, count):
        captured["match"] = match

        async def gen():
            for _ in ():
                yield _

        return gen()

    mock_redis_instance = MagicMock()
    mock_redis_instance.scan_iter = scan_iter
    with patch.object(redis_cache, "init_async_client", return_value=mock_redis_instance):
        await redis_cache.async_scan_iter(pattern="k")
    assert captured["match"] == expected_match


@pytest.mark.parametrize("namespace, expected", [(None, "k"), ("ns", "ns:k")])
def test_increment_cache_namespaces_key(namespace, expected, monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)
    mock_client = MagicMock()
    mock_client.incr.return_value = 5
    mock_client.ttl.return_value = 100
    redis_cache.redis_client = mock_client
    redis_cache.increment_cache(key="k", value=1)
    mock_client.incr.assert_called_once_with(name=expected, amount=1)


@pytest.mark.parametrize("namespace, expected", [(None, "k"), ("ns", "ns:k")])
def test_delete_cache_namespaces_key(namespace, expected, monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace=namespace)
    mock_client = MagicMock()
    redis_cache.redis_client = mock_client
    redis_cache.delete_cache(key="k")
    mock_client.delete.assert_called_once_with(expected)


def _closed_port() -> int:
    """A port with nothing listening, so Redis calls fail fast and deterministically."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_method",
    [
        pytest.param(lambda c: c.async_get_cache("lit4930"), id="async_get_cache"),
        pytest.param(lambda c: c.async_batch_get_cache(["lit4930"]), id="async_batch_get_cache"),
        pytest.param(lambda c: c.async_set_cache("lit4930", "v"), id="async_set_cache"),
        pytest.param(lambda c: c.async_get_ttl("lit4930"), id="async_get_ttl"),
    ],
)
async def test_circuit_breaker_opens_when_method_swallows_redis_failure(call_method):
    """A guarded method that swallows its own Redis error must still count as a failure.

    These methods catch connection errors and return a default so callers degrade instead
    of failing, which is correct. But that returns cleanly through the circuit breaker
    guard, and counting it as a success reset the failure streak on every call, so the
    breaker could never open. An unreachable Redis then stayed in the pool and every
    request kept paying the full socket timeout on it.
    """
    from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD

    cache = await asyncio.to_thread(RedisCache, host="127.0.0.1", port=_closed_port(), socket_timeout=0.5)

    for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD):
        await call_method(cache)

    with pytest.raises(Exception, match="circuit breaker is open"):
        await call_method(cache)


def test_circuit_breaker_open_makes_sync_batch_get_cache_fast_fail(sync_batch_redis_cache, caplog):
    """Once the breaker is open the sync batch read refuses with the typed error instead of a miss.

    Swallowing the refusal into `{}` made every sync batch read on an open breaker emit an ERROR
    log and a service failure event per call, and the DualCache caller could not tell the
    refusal from a dead Redis, so it dropped its in-memory hits too.
    """
    from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD

    for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD):
        assert sync_batch_redis_cache.batch_get_cache(key_list=["lit6729"]) == {}

    caplog.clear()
    with caplog.at_level("INFO"):
        with pytest.raises(RedisCircuitBreakerOpenError):
            sync_batch_redis_cache.batch_get_cache(key_list=["lit6729"])
    sync_batch_redis_cache.redis_client.mget.assert_called()
    assert caplog.records == []


def test_sync_get_cache_failure_feeds_the_breaker_and_logs_a_well_formed_record(sync_batch_redis_cache, caplog):
    """The sync get path swallowed its Redis error without recording it, and its log call was malformed.

    `verbose_logger.error("...: ", e)` passes the exception as a format argument to a message
    with no placeholder, so the record carried no error text. Nothing fed the breaker either,
    so a dead Redis read through this path never opened it.
    """
    from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD

    sync_batch_redis_cache.redis_client.get.side_effect = OSError("redis unavailable")

    with caplog.at_level("ERROR"):
        for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD):
            assert sync_batch_redis_cache.get_cache("lit7468") is None

    assert all("redis unavailable" in record.getMessage() for record in caplog.records)
    assert len(caplog.records) == REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD
    assert sync_batch_redis_cache._health is not None
    assert sync_batch_redis_cache._health.breaker.state == "open"
    with pytest.raises(RedisCircuitBreakerOpenError):
        sync_batch_redis_cache.get_cache("lit7468")


def test_batch_get_counts_raises_where_batch_get_cache_reports_a_miss(sync_batch_redis_cache):
    """A caller that must fall back when Redis is unreachable needs the failure, not zeros.

    The batch read answers a dead Redis with an empty dict, which a counting caller cannot tell
    apart from "every counter is unset". Least-busy routing read that as an idle deployment and
    kept sending traffic to it instead of falling back to this worker's own in-flight counts.
    """
    assert sync_batch_redis_cache.batch_get_cache(key_list=["lit7039"]) == {}

    with pytest.raises(OSError, match="redis unavailable"):
        sync_batch_redis_cache.batch_get_counts(["lit7039"])


@pytest.mark.asyncio
async def test_async_batch_get_counts_raises_where_async_batch_get_cache_reports_a_miss(redis_no_ping: None):
    """Async twin: the async batch read hides the same failure behind an empty dict."""
    failing_client = AsyncMock()
    failing_client.mget.side_effect = OSError("redis unavailable")
    with patch(  # test-quality-ok: RedisCache.__init__ builds its client eagerly, with no injection point
        "litellm._redis.get_redis_client", return_value=MagicMock()
    ):
        cache = RedisCache(host="127.0.0.1", port=_closed_port())

    with patch.object(cache, "init_async_client", return_value=failing_client):
        assert await cache.async_batch_get_cache(key_list=["lit7039"]) == {}

        with pytest.raises(OSError, match="redis unavailable"):
            await cache.async_batch_get_counts(["lit7039"])


@pytest.mark.parametrize("stored", [b"3", "3"])
def test_batch_get_counts_reads_counters_in_order_and_keeps_unset_keys_apart(stored, redis_no_ping: None):
    """Counters come back positionally, so an unset key has to stay a hole rather than shift the
    rest of the row onto the wrong deployments, and a count has to survive whether the client
    hands it back as bytes or as text."""
    with patch(  # test-quality-ok: RedisCache.__init__ builds its client eagerly, with no injection point
        "litellm._redis.get_redis_client", return_value=MagicMock()
    ):
        cache = RedisCache(host="127.0.0.1", port=_closed_port())
    cache.redis_client.mget.return_value = [stored, None, b"0"]

    assert cache.batch_get_counts(["dep-a", "dep-b", "dep-c"]) == (3, None, 0)


def _redis_host_no_other_test_names() -> str:
    """Every cache on one Redis address shares its breaker, failures already counted included."""
    return f"redis-{uuid.uuid4().hex}.invalid"


@pytest.fixture
def sync_batch_cache_with_service_logger(redis_no_ping: None) -> Iterator[tuple[RedisCache, ServiceLogging]]:
    service_logger = ServiceLogging(mock_testing=True)
    failing_client = MagicMock()
    failing_client.mget.side_effect = OSError("redis unavailable")
    with patch(  # test-quality-ok: RedisCache.__init__ builds its client eagerly, with no injection point
        "litellm._redis.get_redis_client", return_value=failing_client
    ):
        cache = RedisCache(host=_redis_host_no_other_test_names(), port=6379, service_logger_obj=service_logger)
    yield cache, service_logger


@pytest.mark.asyncio
async def test_sync_batch_get_cache_reports_a_failed_read_from_a_running_loop(
    sync_batch_cache_with_service_logger: tuple[RedisCache, ServiceLogging],
):
    """A swallowed Redis failure must still be reported as a service failure event.

    The routing strategies call this blocking read from inside the request's event loop,
    and the read hides the Redis error by returning an empty dict. Without an emitted
    failure event, litellm_redis_failed_requests_total stops moving during a Redis
    outage while the success path keeps reporting, so the dashboards read healthy.
    """
    cache, service_logger = sync_batch_cache_with_service_logger
    tasks_before_read = asyncio.all_tasks()

    assert cache.batch_get_cache(key_list=["lit6729"]) == {}
    await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - tasks_before_read)), timeout=5)

    assert service_logger.mock_testing_sync_failure_hook == 1
    assert service_logger.mock_testing_async_failure_hook == 1


def test_sync_batch_get_cache_reports_a_failed_read_from_a_worker_thread(
    sync_batch_cache_with_service_logger: tuple[RedisCache, ServiceLogging],
):
    """The same report must reach the async hook when the caller has no event loop at all."""
    from concurrent.futures import ThreadPoolExecutor

    cache, service_logger = sync_batch_cache_with_service_logger

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(cache.batch_get_cache, key_list=["lit6729"]).result() == {}

    assert service_logger.mock_testing_async_failure_hook == 1


def test_sync_batch_get_cache_reports_a_failed_read_on_an_idle_event_loop(
    sync_batch_cache_with_service_logger: tuple[RedisCache, ServiceLogging],
):
    """The report must also go out when the caller holds an open loop that is not running."""
    cache, service_logger = sync_batch_cache_with_service_logger
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        assert cache.batch_get_cache(key_list=["lit6729"]) == {}
    finally:
        asyncio.set_event_loop(None)
        loop.close()

    assert service_logger.mock_testing_async_failure_hook == 1


def test_sync_batch_get_cache_survives_a_service_callback_that_raises(
    sync_batch_cache_with_service_logger: tuple[RedisCache, ServiceLogging],
    monkeypatch: pytest.MonkeyPatch,
):
    """A failing service callback must not replace the swallowed Redis failure.

    A misconfigured callback raises while emitting (a datadog callback with no
    DD_API_KEY raises at construction), and the failure event is emitted from inside
    the except block that swallows the Redis error. If that exception escapes, a Redis
    outage surfaces to routing as a callback error and the circuit breaker never
    records the failed read.
    """
    from concurrent.futures import ThreadPoolExecutor

    import litellm
    from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD

    cache, service_logger = sync_batch_cache_with_service_logger
    monkeypatch.setattr(litellm, "service_callback", ["prometheus_system"])
    monkeypatch.setattr(
        service_logger,
        "init_prometheus_services_logger_if_none",
        AsyncMock(side_effect=Exception("callback is misconfigured")),
    )

    for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD):
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(cache.batch_get_cache, key_list=["lit6729"]).result() == {}

    with pytest.raises(RedisCircuitBreakerOpenError):
        cache.batch_get_cache(key_list=["lit6729"])


_THRESHOLD: Final = 3


def _health(
    *, failure_threshold: int = _THRESHOLD, recovery_timeout: float = 60.0, timeout_min_duration: float = 5.0
) -> RedisHealth:
    """A breaker no other test shares, so one test opening it cannot fast-fail another."""
    return RedisHealth(
        RedisBreaker(
            RedisBreakerSettings(
                failure_threshold=failure_threshold,
                recovery_timeout=recovery_timeout,
                timeout_min_duration=timeout_min_duration,
            )
        ),
        ServiceLogging(),
    )


def test_call_stack_info_skips_breaker_guard_frames():
    """Guarded methods must still report their real callers in service-log call_type.

    The breaker guards put their own frames between a method body and its caller, so
    without skipping them every guarded method logged the guard machinery instead of
    who actually issued the Redis call.
    """
    from litellm.caching.redis_cache import _get_call_stack_info, _redis_circuit_breaker_guard_sync

    class Guarded:
        _health = _health()

        @_redis_circuit_breaker_guard_sync
        def probe(self):
            return _get_call_stack_info()

    def caller_one():
        return Guarded().probe()

    def caller_two():
        return caller_one()

    assert caller_two() == "caller_one <- caller_two"


@pytest.mark.parametrize("num_frames", [0, 1, 2, -1])
def test_call_stack_info_does_not_retain_caller_payload(num_frames: int) -> None:
    from litellm.caching.redis_cache import _get_call_stack_info

    def cache_method(_payload: object) -> str:
        return _get_call_stack_info(num_frames)

    payload: Final = object()
    references_before: Final = sys.getrefcount(payload)
    cache_method(payload)
    assert sys.getrefcount(payload) == references_before


def test_call_stack_info_skips_guard_frames_when_deployed_without_sources(monkeypatch: pytest.MonkeyPatch):
    """Guard-frame skipping must survive a bytecode-only deployment.

    Shipping `.pyc` files without their `.py` sources leaves the module's `__file__` pointing
    at the compiled file while every frame still carries the compile-time source path, so a
    check comparing those two paths stops skipping and the service log then names the guard
    machinery instead of the real caller.
    """
    from litellm.caching import redis_cache as redis_cache_module
    from litellm.caching.redis_cache import _get_call_stack_info, _redis_circuit_breaker_guard_sync

    monkeypatch.setattr(redis_cache_module, "__file__", redis_cache_module.__file__ + "c")

    class Guarded:
        _health = _health()

        @_redis_circuit_breaker_guard_sync
        def probe(self):
            return _get_call_stack_info()

    def caller_one():
        return Guarded().probe()

    def caller_two():
        return caller_one()

    assert caller_two() == "caller_one <- caller_two"


@pytest.mark.asyncio
async def test_circuit_breaker_success_still_resets_the_failure_streak():
    """A reachable Redis must keep the breaker closed, however many earlier calls failed.

    The guard now records success only when nothing failed while the method ran, so this
    pins the other half of that contract: a call that genuinely reaches Redis has to clear
    the streak, or a healthy Redis would eventually be evicted from the pool.
    """
    from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD

    cache = await asyncio.to_thread(RedisCache, host="127.0.0.1", port=_closed_port(), socket_timeout=0.5)
    assert cache._health is not None

    for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD - 1):
        await cache.async_get_cache("lit4930")
    assert cache._health.breaker.state == "closed"

    reachable_redis = AsyncMock()
    reachable_redis.get.return_value = None
    with patch.object(cache, "init_async_client", return_value=reachable_redis):
        await cache.async_get_cache("lit4930")

    for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD - 1):
        await cache.async_get_cache("lit4930")

    assert cache._health.breaker.state == "closed", "one success must clear the streak"


@pytest.mark.asyncio
async def test_circuit_breaker_covers_lua_script_execution():
    """Lua script execution must feed the breaker like every other Redis call.

    The v3 rate limiter issues all of its Redis traffic through async_register_script, so
    leaving that path unguarded meant the coordination calls during an outage never
    counted toward taking Redis out of the pool and kept paying a full socket timeout
    each, which is the traffic the outage hurts most.
    """
    from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD

    server = FakeServer()
    server.connected = False
    with patch("litellm._redis.get_redis_client", return_value=MagicMock()):
        cache = await asyncio.to_thread(RedisCache, host=_redis_host_no_other_test_names(), port=6379)
    async with FakeRedis(server=server) as client:
        with patch.object(cache, "init_async_client", return_value=client):
            run_script = cache.async_register_script("return 1")
            for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD):
                with pytest.raises(RedisConnectionError):
                    await run_script(keys=["lit4930"], args=[1])

            with pytest.raises(RedisCircuitBreakerOpenError, match="circuit breaker is open"):
                await run_script(keys=["lit4930"], args=[1])


@pytest.mark.asyncio
async def test_getrange_without_tripping_breaker_skips_redis_while_the_breaker_is_open():
    from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD

    cache: Final = await asyncio.to_thread(RedisCache, host="127.0.0.1", port=_closed_port(), socket_timeout=0.5)
    for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD):
        with pytest.raises(RedisConnectionError):
            await cache.async_getrange("polling:1", 0, 11)

    with patch.object(cache, "init_async_client", return_value=FakeRedis(server=FakeServer())):
        with pytest.raises(RedisCircuitBreakerOpenError):
            await cache.async_getrange_without_tripping_breaker("polling:1", 0, 11)


@pytest.mark.asyncio
async def test_a_call_that_cannot_trip_the_breaker_still_probes_it_closed_once_redis_recovers():
    from litellm.caching.redis_cache import _run_without_tripping_breaker

    health: Final = _health(recovery_timeout=0.0)

    async def answers() -> str:
        return "in_progress"

    for _ in range(_THRESHOLD):
        health.breaker.record_failure(False)
    assert health.breaker.state == "open"

    assert await _run_without_tripping_breaker(health, "op", answers) == "in_progress"
    assert health.breaker.state == "closed"


@pytest.mark.asyncio
async def test_a_call_that_cannot_trip_the_breaker_clears_the_failure_streak_when_it_succeeds():
    from litellm.caching.redis_cache import _run_without_tripping_breaker

    health: Final = _health()

    async def answers() -> str:
        return "in_progress"

    for _ in range(_THRESHOLD - 1):
        health.breaker.record_failure(False)
    assert await _run_without_tripping_breaker(health, "op", answers) == "in_progress"
    health.breaker.record_failure(False)

    assert health.breaker.state == "closed"


@pytest.mark.asyncio
async def test_a_call_that_cannot_trip_the_breaker_does_not_open_it_by_failing():
    from redis.exceptions import ConnectionError as RedisConnectionError

    from litellm.caching.redis_cache import _run_without_tripping_breaker

    health: Final = _health()

    async def redis_is_down() -> str:
        raise RedisConnectionError("redis unreachable")

    for _ in range(_THRESHOLD + 1):
        with pytest.raises(RedisConnectionError):
            await _run_without_tripping_breaker(health, "op", redis_is_down)

    assert health.breaker.state == "closed"


@pytest.mark.asyncio
async def test_a_call_that_fails_after_another_caller_opened_the_breaker_delays_the_recovery_probe():
    from redis.exceptions import ConnectionError as RedisConnectionError

    from litellm.caching.redis_cache import _run_without_tripping_breaker

    recovery_timeout: Final = 0.5
    health: Final = _health(recovery_timeout=recovery_timeout)
    in_flight: Final = asyncio.Event()
    breaker_opened: Final = asyncio.Event()

    async def fails_after_the_breaker_opened() -> str:
        in_flight.set()
        await asyncio.wait_for(breaker_opened.wait(), timeout=5)
        await asyncio.sleep(recovery_timeout * 0.8)
        raise RedisConnectionError("redis unreachable")

    call: Final = asyncio.create_task(_run_without_tripping_breaker(health, "op", fails_after_the_breaker_opened))
    await asyncio.wait_for(in_flight.wait(), timeout=5)
    for _ in range(_THRESHOLD):
        health.breaker.record_failure(False)
    breaker_opened.set()
    with pytest.raises(RedisConnectionError):
        await call

    await asyncio.sleep(recovery_timeout * 0.5)
    assert health.breaker.admit() is None
    await asyncio.sleep(recovery_timeout * 0.8)
    assert health.breaker.admit() is not None


@pytest.mark.asyncio
async def test_concurrent_success_is_not_cancelled_by_another_calls_failure():
    """One caller's failure must not discard a different caller's success.

    A breaker is shared by every concurrent caller, so tracking "did this call fail" on the
    breaker itself cannot tell my failure from someone else's. A Redis that is still
    answering would then be evicted from the pool by unrelated in-flight failures, which is
    the opposite of the outage this guard exists to handle.
    """
    from redis.exceptions import ConnectionError as RedisConnectionError

    from litellm.caching.redis_cache import _record_swallowed_redis_failure, _run_under_circuit_breaker

    health = _health()

    # The failure has to land after both calls are already in flight, which is the only
    # ordering where a shared counter confuses the two. Failing before the healthy call
    # starts would leave its snapshot correct and prove nothing.
    async def run_one_round() -> None:
        healthy_call_in_flight = asyncio.Event()
        failure_recorded = asyncio.Event()

        async def swallows_a_failure() -> None:
            await asyncio.wait_for(healthy_call_in_flight.wait(), timeout=5)
            _record_swallowed_redis_failure(health, RedisConnectionError("redis unreachable"))
            failure_recorded.set()

        async def succeeds_while_the_other_fails() -> str:
            healthy_call_in_flight.set()
            await asyncio.wait_for(failure_recorded.wait(), timeout=5)
            return "ok"

        await asyncio.gather(
            _run_under_circuit_breaker(health, "failing", swallows_a_failure),
            _run_under_circuit_breaker(health, "healthy", succeeds_while_the_other_fails),
        )

    for _ in range(_THRESHOLD + 1):
        await run_one_round()

    assert health.breaker.state == "closed", "a Redis answering every round must stay in the pool"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, opens_breaker",
    [
        pytest.param("ConnectionError", True, id="connection_refused_is_unhealthy"),
        pytest.param("TimeoutError", False, id="timeout_burst_is_ambiguous"),
        pytest.param("BusyLoadingError", True, id="loading_is_unhealthy"),
        pytest.param("ResponseError", False, id="wrong_type_command_is_not"),
        pytest.param("DataError", False, id="bad_data_is_not"),
    ],
)
async def test_only_connectivity_failures_open_the_breaker(error, opens_breaker):
    """Command and data errors must not count against Redis health.

    They say nothing about connectivity, and a caller able to provoke them (an INCR against
    a non-numeric value, say) could otherwise trip the shared breaker on demand and drop
    rate limiting to per-process counters, which spreading traffic across replicas outruns.

    A rapid burst of timeouts is ambiguous too: the async timeout includes event-loop
    scheduling delay, so a loop stall times out every queued call at once against a
    healthy Redis. It must not open the breaker until the streak spans a minimum duration.
    """
    import redis.exceptions

    from litellm.caching.redis_cache import _run_under_circuit_breaker

    health = _health()
    raised = getattr(redis.exceptions, error)("boom")

    async def failing_call():
        raise raised

    for _ in range(_THRESHOLD):
        with pytest.raises(type(raised)):
            await _run_under_circuit_breaker(health, "op", failing_call)

    with pytest.raises(Exception, match="circuit breaker is open" if opens_breaker else "boom"):
        await _run_under_circuit_breaker(health, "op", failing_call)

    assert health.breaker.state == ("open" if opens_breaker else "closed")


@pytest.mark.asyncio
async def test_a_recovery_probe_redis_rejects_still_closes_the_breaker():
    """A command error is Redis answering, so a probe that gets one proves Redis is back.

    Leaving that probe unsettled counted it as a failure and reopened the breaker for another
    recovery timeout, so every Redis call kept fast-failing against a Redis that was serving.
    """
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redis.exceptions import ResponseError

    from litellm.caching.redis_cache import _run_under_circuit_breaker

    health = _health(recovery_timeout=0.05)

    async def failing(error: Exception) -> None:
        raise error

    for _ in range(_THRESHOLD):
        with pytest.raises(RedisConnectionError):
            await _run_under_circuit_breaker(health, "op", lambda: failing(RedisConnectionError("refused")))
    assert health.breaker.state == "open"
    await asyncio.sleep(0.06)

    with pytest.raises(ResponseError):
        await _run_under_circuit_breaker(health, "op", lambda: failing(ResponseError("WRONGTYPE")))

    assert health.breaker.state == "closed"


@pytest.mark.asyncio
async def test_a_replica_refusing_a_write_does_not_reset_a_run_of_failures():
    """During a failover the old primary answers writes with READONLY between connection failures.

    Counting that reply as a success reset the streak, so the breaker never opened and every
    other call kept waiting out its socket timeout.
    """
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redis.exceptions import ReadOnlyError

    from litellm.caching.redis_cache import _run_under_circuit_breaker

    health = _health()

    async def failing(error: Exception) -> None:
        raise error

    for _ in range(_THRESHOLD - 1):
        with pytest.raises(RedisConnectionError):
            await _run_under_circuit_breaker(health, "op", lambda: failing(RedisConnectionError("refused")))
    with pytest.raises(ReadOnlyError):
        await _run_under_circuit_breaker(health, "op", lambda: failing(ReadOnlyError("READONLY")))
    with pytest.raises(RedisConnectionError):
        await _run_under_circuit_breaker(health, "op", lambda: failing(RedisConnectionError("refused")))

    assert health.breaker.state == "open"


def test_a_new_redis_cache_shows_its_breaker_in_the_state_gauge(monkeypatch: pytest.MonkeyPatch):
    from prometheus_client import REGISTRY

    from litellm.caching.redis_cache import redis_breaker_state_counts

    monkeypatch.setattr(litellm, "service_callback", ["prometheus_system"])

    cache = RedisCache(host=f"gauge-{uuid.uuid4().hex}.invalid", port=6379)

    assert cache.store_settings.breaker is not None
    assert REGISTRY.get_sample_value("litellm_redis_circuit_breaker_state", {"state": "closed"}) == (
        redis_breaker_state_counts().get("closed", 0)
    )


@pytest.mark.asyncio
async def test_event_loop_stall_timeout_burst_keeps_breaker_closed():
    """One blocking stall of the worker event loop must not trip the breaker.

    Every operation already waiting on the loop times out together when the loop resumes,
    so a purely consecutive threshold is satisfied instantly even though the Redis on the
    other end (here an in-process fake that answers immediately) is healthy.

    The fake checks its own client deadline against the clock, the way a client library
    does, rather than wrapping the call in asyncio.wait_for: before 3.12 wait_for returns
    the inner result when the inner future also completed during the stall, so the burst
    never materialises and the test cannot exercise the duration gate.
    """
    import time as time_mod

    from redis.exceptions import TimeoutError as RedisTimeoutError

    from litellm.caching.redis_cache import _run_under_circuit_breaker

    health = _health(timeout_min_duration=5.0)

    async def healthy_redis_call_with_client_timeout():
        deadline = time_mod.monotonic() + 0.05
        await asyncio.sleep(0.001)
        if time_mod.monotonic() > deadline:
            raise RedisTimeoutError("read timed out")
        return "ok"

    async def stall_the_loop():
        await asyncio.sleep(0)
        time_mod.sleep(0.2)

    results = await asyncio.gather(
        *(_run_under_circuit_breaker(health, "op", healthy_redis_call_with_client_timeout) for _ in range(8)),
        stall_the_loop(),
        return_exceptions=True,
    )
    timeouts = [r for r in results if isinstance(r, RedisTimeoutError)]
    assert len(timeouts) >= _THRESHOLD, "the stall must time out a full burst"

    assert health.breaker.state == "closed", "a healthy Redis behind one loop stall must stay in the pool"
    assert await _run_under_circuit_breaker(health, "op", healthy_redis_call_with_client_timeout) == "ok"


@pytest.mark.asyncio
async def test_persistent_timeouts_still_open_the_breaker():
    """A real outage that surfaces only as timeouts must still open the breaker.

    Once the timeout-only streak spans the minimum duration with no success in between,
    Redis is genuinely unusable from this worker and protection has to kick in.
    """
    from redis.exceptions import TimeoutError as RedisTimeoutError

    from litellm.caching.redis_cache import _run_under_circuit_breaker

    health = _health(timeout_min_duration=0.1)

    async def timing_out_call():
        raise RedisTimeoutError("read timed out")

    for _ in range(_THRESHOLD):
        with pytest.raises(RedisTimeoutError):
            await _run_under_circuit_breaker(health, "op", timing_out_call)
    assert health.breaker.state == "closed", "the burst has not spanned the minimum duration yet"

    await asyncio.sleep(0.12)
    with pytest.raises(RedisTimeoutError):
        await _run_under_circuit_breaker(health, "op", timing_out_call)

    assert health.breaker.state == "open"


async def _eventually(condition: Callable[[], bool]) -> None:
    """Breaker transitions reach ServiceLogging from the native runtime, a moment after the call that caused them."""
    deadline: Final = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert condition()


@pytest.mark.asyncio
async def test_breaker_metrics_track_state_and_failure_class(monkeypatch: pytest.MonkeyPatch):
    """Breaker accounting must be observable: failure class, transitions, and state."""
    from prometheus_client import REGISTRY
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redis.exceptions import TimeoutError as RedisTimeoutError

    from litellm.caching.redis_cache import _run_under_circuit_breaker, redis_breaker_state_counts
    from litellm.rust_bridge.host import redis_events

    monkeypatch.setattr(litellm, "service_callback", ["prometheus_system"])
    service_logger: Final = ServiceLogging()
    monkeypatch.setattr(redis_events, "_service_logging", lambda: service_logger)

    def sample(name, labels=None):
        return REGISTRY.get_sample_value(name, labels) or 0.0

    gc.collect()
    timeout_before: Final = sample("litellm_redis_circuit_breaker_failures_total", {"failure_class": "timeout"})
    hard_before: Final = sample("litellm_redis_circuit_breaker_failures_total", {"failure_class": "connectivity"})
    opened_before: Final = sample("litellm_redis_circuit_breaker_transitions_total", {"state": "open"})
    state_counts_before: Final = redis_breaker_state_counts()
    open_gauge_before: Final = state_counts_before.get("open", 0)
    closed_gauge_before: Final = state_counts_before.get("closed", 0)

    health: Final = RedisHealth(
        RedisBreaker(RedisBreakerSettings(failure_threshold=2, recovery_timeout=0.05, timeout_min_duration=5.0)),
        service_logger,
    )

    async def failing(error: Exception) -> None:
        raise error

    for error in (RedisTimeoutError("t"), RedisConnectionError("refused"), RedisConnectionError("refused")):
        with pytest.raises(type(error)):
            await _run_under_circuit_breaker(health, "op", lambda error=error: failing(error))

    assert sample("litellm_redis_circuit_breaker_failures_total", {"failure_class": "timeout"}) == timeout_before + 1
    assert sample("litellm_redis_circuit_breaker_failures_total", {"failure_class": "connectivity"}) == hard_before + 2
    await _eventually(
        lambda: sample("litellm_redis_circuit_breaker_transitions_total", {"state": "open"}) == opened_before + 1
    )
    assert sample("litellm_redis_circuit_breaker_state", {"state": "open"}) == open_gauge_before + 1
    assert sample("litellm_redis_circuit_breaker_state", {"state": "closed"}) == closed_gauge_before

    async def succeeding() -> str:
        return "ok"

    await asyncio.sleep(0.06)
    assert await _run_under_circuit_breaker(health, "op", succeeding) == "ok"
    await _eventually(
        lambda: sample("litellm_redis_circuit_breaker_state", {"state": "closed"}) == closed_gauge_before + 1
    )
    assert sample("litellm_redis_circuit_breaker_state", {"state": "open"}) == open_gauge_before


def test_prometheus_services_logger_starts_from_the_breakers_already_built(monkeypatch: pytest.MonkeyPatch):
    """A breaker built before prometheus_system is on shows up in the state gauge once the services logger starts."""
    from prometheus_client import REGISTRY

    from litellm.caching.redis_cache import redis_breaker_state_counts

    monkeypatch.setattr(litellm, "service_callback", [])
    early: Final = _health()
    assert early.breaker.state == "closed"

    monkeypatch.setattr(litellm, "service_callback", ["prometheus_system"])
    gc.collect()
    ServiceLogging()
    assert (
        REGISTRY.get_sample_value("litellm_redis_circuit_breaker_state", {"state": "closed"})
        == (redis_breaker_state_counts()["closed"])
    )


def test_sync_guard_counts_a_timeout_as_a_timeout():
    from redis.exceptions import TimeoutError as RedisTimeoutError

    from litellm.caching.redis_cache import _run_under_circuit_breaker_sync

    health = _health(timeout_min_duration=5.0)

    def timing_out_call() -> str:
        raise RedisTimeoutError("read timed out")

    for _ in range(6):
        with pytest.raises(RedisTimeoutError):
            _run_under_circuit_breaker_sync(health, "op", timing_out_call)

    assert health.breaker.state == "closed"


@pytest.mark.asyncio
async def test_stale_success_during_the_recovery_probe_leaves_the_breaker_to_the_probe():
    """A call admitted before the trip that finishes while HALF_OPEN must not close the breaker.

    Only the one call designated as the recovery probe has actually reached Redis after the
    outage, so closing on the straggler's success resumed full Redis traffic before the probe
    had proven anything.
    """
    from litellm.caching.redis_cache import _run_under_circuit_breaker

    health = _health(recovery_timeout=0.05)
    stale_admitted = asyncio.Event()
    stale_release = asyncio.Event()
    probe_admitted = asyncio.Event()
    probe_release = asyncio.Event()

    async def stale_call() -> str:
        stale_admitted.set()
        await stale_release.wait()
        return "stale"

    async def probe_call() -> str:
        probe_admitted.set()
        await probe_release.wait()
        return "probe"

    stale = asyncio.ensure_future(_run_under_circuit_breaker(health, "op", stale_call))
    await stale_admitted.wait()
    for _ in range(_THRESHOLD):
        health.breaker.record_failure(False)
    assert health.breaker.state == "open"
    await asyncio.sleep(0.06)
    probe = asyncio.ensure_future(_run_under_circuit_breaker(health, "op", probe_call))
    await probe_admitted.wait()
    assert health.breaker.state == "half_open"

    stale_release.set()
    assert await stale == "stale"

    assert health.breaker.state == "half_open", "the straggler must not close the breaker for the probe"
    assert health.breaker.admit() is None

    probe_release.set()
    assert await probe == "probe"

    assert health.breaker.state == "closed"


@pytest.mark.asyncio
async def test_redis_failures_through_the_cache_fast_fail_the_native_store_on_the_same_redis():
    """A Redis the cache found unreachable must fast-fail the native stores on it too, without another socket wait.

    The cache and the native client each kept a breaker, so a management call that wrote a spend counter
    through the native store after the cache's breaker had opened still waited a full socket timeout.
    """
    from redis.exceptions import ConnectionError as RedisConnectionError

    from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD
    from litellm.redis.stores.connection import connect

    cache: Final = await asyncio.to_thread(RedisCache, host="127.0.0.1", port=_closed_port(), socket_timeout=0.5)
    store: Final = connect(cache).spend_counters()
    unreachable: Final = AsyncMock()
    unreachable.ttl.side_effect = RedisConnectionError("refused")

    with patch.object(cache, "init_async_client", return_value=unreachable):
        for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD):
            assert await cache.async_get_ttl("lit4930") is None

    with pytest.raises(Exception, match="circuit breaker is open"):
        await store.set("spend:key:lit4930", 1.0, 60)


@pytest.mark.asyncio
async def test_caches_on_one_redis_share_its_breaker_whatever_their_namespace():
    """Every cache on a Redis must learn its outage together, so the native client that the first one built,
    which every later cache on that Redis reuses, fast-fails for all of them."""
    from redis.exceptions import ConnectionError as RedisConnectionError

    from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD

    port: Final = _closed_port()
    first: Final = await asyncio.to_thread(RedisCache, host="127.0.0.1", port=port, namespace="first")
    second: Final = await asyncio.to_thread(RedisCache, host="127.0.0.1", port=port, namespace="second")
    elsewhere: Final = await asyncio.to_thread(RedisCache, host="127.0.0.1", port=_closed_port(), namespace="first")
    unreachable: Final = AsyncMock()
    unreachable.ttl.side_effect = RedisConnectionError("refused")

    with patch.object(first, "init_async_client", return_value=unreachable):
        for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD):
            assert await first.async_get_ttl("lit4930") is None

    assert second._health is not None and second._health.breaker.state == "open"
    assert elsewhere._health is not None and elsewhere._health.breaker.state == "closed"


@pytest.mark.asyncio
async def test_native_store_failures_fast_fail_the_cache_on_the_same_redis():
    """The native client's failures open the breaker the cache admits through, so neither stack relearns an outage."""
    from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD
    from litellm.redis.stores.connection import connect

    cache: Final = await asyncio.to_thread(RedisCache, host="127.0.0.1", port=_closed_port(), socket_timeout=0.5)
    store: Final = connect(cache).spend_counters()
    unreached: Final = AsyncMock()

    for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD):
        with pytest.raises(Exception, match=r"(?i)connect"):
            await store.set("spend:key:lit4930", 1.0, 60)

    with patch.object(cache, "init_async_client", return_value=unreached):
        with pytest.raises(RedisCircuitBreakerOpenError):
            await cache.async_get_ttl("lit4930")
    assert unreached.mock_calls == []


def test_timeouts_during_a_blip_log_once_per_interval_not_once_per_call(sync_batch_redis_cache, caplog, monkeypatch):
    """A timeout streak logs its first failure plus one summary per interval; other failures log per call."""
    import logging

    from redis.exceptions import TimeoutError as RedisTimeoutError

    from litellm.caching import redis_cache as redis_cache_module
    from litellm.caching.redis_cache import RedisTimeoutLogThrottle

    clock = MagicMock(return_value=1_000.0)
    monkeypatch.setattr(
        redis_cache_module, "redis_timeout_log_throttle", RedisTimeoutLogThrottle(interval=5.0, clock=clock)
    )
    sync_batch_redis_cache.redis_client.get.side_effect = RedisTimeoutError("Timeout reading from 127.0.0.1:6379")
    sync_batch_redis_cache.redis_client.mget.side_effect = RedisTimeoutError("Timeout reading from 127.0.0.1:6379")

    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        for _ in range(200):
            assert sync_batch_redis_cache.get_cache("lit7520") is None
        assert sync_batch_redis_cache.batch_get_cache(key_list=["lit7520"]) == {}

    timeout_records = [r for r in caplog.records if "Timeout reading from" in r.getMessage()]
    assert len(timeout_records) == 201, "every timeout must stay visible at DEBUG"
    assert [r.getMessage() for r in timeout_records if r.levelno >= logging.WARNING] == [
        "litellm.caching.caching: get() - Got exception from REDIS: Timeout reading from 127.0.0.1:6379"
    ]
    assert timeout_records[0].levelno == logging.ERROR
    assert timeout_records[0].filename == "redis_cache.py"
    assert timeout_records[0].lineno != timeout_records[-1].lineno, "the record must point at the cache operation"

    caplog.clear()
    clock.return_value += 5.0
    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        assert sync_batch_redis_cache.batch_get_cache(key_list=["lit7520"]) == {}
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (
            logging.ERROR,
            "Error occurred in batch get cache: Timeout reading from 127.0.0.1:6379"
            " (200 more Redis timeouts since the previous Redis timeout line were logged at DEBUG)",
        )
    ]

    caplog.clear()
    sync_batch_redis_cache.redis_client.get.side_effect = OSError("redis unavailable")
    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        for _ in range(3):
            assert sync_batch_redis_cache.get_cache("lit7520") is None
    assert [r.levelno for r in caplog.records if "redis unavailable" in r.getMessage()] == [logging.ERROR] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_method",
    [
        pytest.param(lambda c: c.async_set_cache_pipeline([("lit7520", "v")]), id="async_set_cache_pipeline"),
        pytest.param(
            lambda c: c.async_set_cache_pipeline_with_ttls([("lit7520", "v", 60.0)]),
            id="async_set_cache_pipeline_with_ttls",
        ),
        pytest.param(lambda c: c.async_set_cache_sadd("lit7520", ["v"], ttl=None), id="async_set_cache_sadd"),
        pytest.param(lambda c: c.async_increment("lit7520", 1.0), id="async_increment"),
        pytest.param(
            lambda c: c.async_increment_pipeline([{"key": "lit7520", "increment_value": 1.0, "ttl": 60}]),
            id="async_increment_pipeline",
        ),
        pytest.param(lambda c: c.async_rpush("lit7520", ["v"]), id="async_rpush"),
        pytest.param(
            lambda c: c.async_rpush_pipeline([{"key": "lit7520", "values": ["v"]}]), id="async_rpush_pipeline"
        ),
        pytest.param(lambda c: c.async_lpop("lit7520"), id="async_lpop"),
        pytest.param(lambda c: c.async_lpop_pipeline([{"key": "lit7520", "count": 1}]), id="async_lpop_pipeline"),
    ],
)
async def test_write_path_timeouts_inside_the_interval_stay_at_debug(call_method, caplog, monkeypatch, redis_no_ping):
    """A write or list operation timing out mid-streak is counted by the throttle instead of logging its own ERROR."""
    import contextlib
    import logging

    from redis.exceptions import TimeoutError as RedisTimeoutError

    from litellm.caching import redis_cache as redis_cache_module
    from litellm.caching.redis_cache import RedisTimeoutLogThrottle

    clock = MagicMock(return_value=1_000.0)
    throttle = RedisTimeoutLogThrottle(interval=5.0, clock=clock)
    assert throttle.admit() == 0
    monkeypatch.setattr(redis_cache_module, "redis_timeout_log_throttle", throttle)

    timeout = RedisTimeoutError("Timeout reading from 127.0.0.1:6379")
    client = MagicMock()
    client.pipeline.return_value.__aenter__.side_effect = timeout
    client.sadd = AsyncMock(side_effect=timeout)
    client.incrbyfloat = AsyncMock(side_effect=timeout)
    client.rpush = AsyncMock(side_effect=timeout)
    client.lpop = AsyncMock(side_effect=timeout)
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    cache = RedisCache()

    with (
        patch.object(cache, "init_async_client", return_value=client),
        caplog.at_level(logging.DEBUG, logger="LiteLLM"),
    ):
        with contextlib.suppress(RedisTimeoutError):
            await call_method(cache)

    timeout_records = [r for r in caplog.records if "Timeout reading from" in r.getMessage()]
    assert [(r.levelno, r.filename) for r in timeout_records] == [(logging.DEBUG, "redis_cache.py")]
    clock.return_value += 5.0
    assert throttle.admit() == 1


@pytest.mark.asyncio
async def test_pool_wait_timeout_is_a_timeout_failure_not_hard_connectivity():
    """A saturated blocking pool must not open the breaker before the timeout minimum duration.

    redis-py's async BlockingConnectionPool gives up waiting for a free connection by raising
    ConnectionError("No connection available.") chained from asyncio.TimeoutError. Redis itself
    is healthy in that case, so the failure has to be classed as a timeout and stay behind the
    duration gate instead of being counted as a hard connectivity failure.
    """
    from fakeredis import FakeServer
    from fakeredis.aioredis import FakeConnection
    from redis.asyncio import BlockingConnectionPool, Redis
    from redis.exceptions import ConnectionError as RedisConnectionError

    from litellm.caching.redis_cache import _run_under_circuit_breaker

    pool = BlockingConnectionPool(connection_class=FakeConnection, server=FakeServer(), max_connections=1, timeout=0.01)
    client = Redis(connection_pool=pool)
    health = _health(timeout_min_duration=5.0)

    busy_connection = await pool.get_connection()
    try:
        for _ in range(_THRESHOLD * 2):
            with pytest.raises(RedisConnectionError, match="No connection available"):
                await _run_under_circuit_breaker(health, "op", lambda: client.get("k"))
    finally:
        await pool.release(busy_connection)

    assert health.breaker.state == "closed", "a busy pool is a timeout gated on duration, not a dead Redis"
    assert await _run_under_circuit_breaker(health, "op", lambda: client.get("k")) is None
    await client.aclose()


@pytest.mark.asyncio
async def test_cluster_pool_exhaustion_is_a_timeout_failure_not_hard_connectivity():
    """The async cluster client has no blocking pool: a node whose max_connections are all busy raises
    MaxConnectionsError at once. That is the cluster shape of a busy pool, so it must sit behind the
    timeout duration gate like the standalone pool's wait timeout instead of opening the breaker."""
    from redis import exceptions as redis_exceptions

    max_connections_error = cast(  # cast-ok: types-redis 4.6 stubs predate MaxConnectionsError
        "type[Exception]",
        redis_exceptions.MaxConnectionsError,  # pyright: ignore[reportAttributeAccessIssue]  # old stubs
    )

    from litellm.caching.redis_cache import _run_under_circuit_breaker

    health = _health(timeout_min_duration=5.0)

    async def pool_exhausted() -> None:
        raise max_connections_error()

    for _ in range(_THRESHOLD * 2):
        with pytest.raises(max_connections_error):
            await _run_under_circuit_breaker(health, "op", pool_exhausted)

    assert health.breaker.state == "closed", "an exhausted client-side pool is a timeout, not a dead Redis"


def test_timeout_classification_follows_the_explicit_cause_chain_only():
    from redis.exceptions import ConnectionError as RedisConnectionError

    from litellm.caching.redis_cache import is_redis_timeout_failure

    def raise_chained_from_timeout() -> None:
        try:
            raise asyncio.TimeoutError()
        except asyncio.TimeoutError as err:
            raise RedisConnectionError("No connection available.") from err

    def raise_while_handling_timeout() -> None:
        try:
            raise asyncio.TimeoutError()
        except asyncio.TimeoutError:
            raise RedisConnectionError("refused")

    with pytest.raises(RedisConnectionError) as chained:
        raise_chained_from_timeout()
    with pytest.raises(RedisConnectionError) as contextual:
        raise_while_handling_timeout()

    assert is_redis_timeout_failure(chained.value) is True
    assert is_redis_timeout_failure(contextual.value) is False
    assert is_redis_timeout_failure(RedisConnectionError("refused")) is False


class _RoundTripCountingRedis:
    """Fake redis.asyncio client: one round trip per awaited command or pipeline execute."""

    def __init__(self, ttl: int) -> None:
        self.values: dict[str, float] = {}
        self.ttls: dict[str, int] = {}
        self.round_trips = 0
        self._initial_ttl = ttl

    async def incrbyfloat(self, name: str, amount: float) -> float:
        self.round_trips += 1
        return self._incr(name, amount)

    async def expire(self, name: str, time: int) -> bool:
        self.round_trips += 1
        self.ttls[name] = time
        return True

    def _incr(self, name: str, amount: float) -> float:
        self.values[name] = self.values.get(name, 0.0) + amount
        self.ttls.setdefault(name, self._initial_ttl)
        return self.values[name]

    def pipeline(self, transaction: bool) -> "_RoundTripCountingRedis._Pipeline":
        return _RoundTripCountingRedis._Pipeline(self)

    class _Pipeline:
        def __init__(self, client: "_RoundTripCountingRedis") -> None:
            self._client = client
            self._commands: list[tuple[str, tuple[object, ...]]] = []

        async def __aenter__(self) -> "_RoundTripCountingRedis._Pipeline":
            return self

        async def __aexit__(self, *exc_info: object) -> None:
            return None

        def incrbyfloat(self, name: str, amount: float) -> None:
            self._commands.append(("incrbyfloat", (name, amount)))

        def expire(self, name: str, time: int) -> None:
            self._commands.append(("expire", (name, time)))

        def ttl(self, name: str) -> None:
            self._commands.append(("ttl", (name,)))

        async def execute(self) -> list[object]:
            self._client.round_trips += 1
            results: list[object] = []
            for command, args in self._commands:
                if command == "incrbyfloat":
                    results.append(self._client._incr(str(args[0]), float(args[1])))  # pyright: ignore[reportArgumentType]  # fake stores str/float
                elif command == "expire":
                    self._client.ttls[str(args[0])] = int(args[1])  # pyright: ignore[reportArgumentType]  # fake stores int
                    results.append(True)
                else:
                    results.append(self._client.ttls.get(str(args[0]), -2))
            return results


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refresh_ttl", "existing_ttl", "expected_round_trips", "expected_ttl"),
    [
        pytest.param(True, 100, 2, 60, id="refresh_ttl: INCRBYFLOAT+EXPIRE in one round trip each"),
        pytest.param(False, 100, 2, 100, id="keep ttl: INCRBYFLOAT+TTL in one round trip each, no EXPIRE"),
        pytest.param(False, -1, 3, 60, id="unexpiring key: INCRBYFLOAT+TTL then EXPIRE once, 1 trip after"),
    ],
)
async def test_async_increment_pipelines_the_ttl_command(
    monkeypatch, redis_no_ping, refresh_ttl, existing_ttl, expected_round_trips, expected_ttl
):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace="ns")
    client = _RoundTripCountingRedis(ttl=existing_ttl)

    with patch.object(redis_cache, "init_async_client", return_value=client):
        first = await redis_cache.async_increment(key="spend:key:k", value=1.5, ttl=60, refresh_ttl=refresh_ttl)
        second = await redis_cache.async_increment(key="spend:key:k", value=2.0, ttl=60, refresh_ttl=refresh_ttl)

    assert (first, second) == (1.5, 3.5)
    assert client.values == {"ns:spend:key:k": 3.5}
    assert client.ttls == {"ns:spend:key:k": expected_ttl}
    assert client.round_trips == expected_round_trips


class _SetRecordingPipeline:
    def __init__(self) -> None:
        self.sets: list[tuple[str, str, timedelta | None]] = []
        self.executes = 0

    async def __aenter__(self) -> "_SetRecordingPipeline":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    def set(self, name: str, value: str, ex: timedelta | None) -> None:
        self.sets.append((name, value, ex))

    async def execute(self) -> list[bool]:
        self.executes += 1
        return [True] * len(self.sets)


def test_batch_cache_write_flushes_scoped_ttls_on_successive_event_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    async def execute() -> list[bool]:
        await asyncio.sleep(0)
        return [True]

    monkeypatch.setattr("litellm._redis.get_redis_client", MagicMock())
    pipes: Final = tuple(MagicMock(execute=AsyncMock(side_effect=execute)) for _ in range(4))
    client: Final = MagicMock(
        pipeline=MagicMock(side_effect=tuple(MagicMock(__aenter__=AsyncMock(return_value=pipe)) for pipe in pipes))
    )
    monkeypatch.setattr("litellm._redis.get_redis_async_client", MagicMock(return_value=client))
    cache: Final = RedisCache(host="batch-write-loop-test", namespace="ns")

    async def write_pair(prefix: str) -> None:
        await asyncio.gather(
            cache.batch_cache_write(f"{prefix}:a", "first", scoped_ttl=7),
            cache.batch_cache_write(f"{prefix}:b", "second", scoped_ttl=13),
        )

    asyncio.run(write_pair("one"))
    asyncio.run(write_pair("two"))

    assert client.pipeline.call_count == 4
    assert tuple(pipe.set.call_args_list for pipe in pipes) == (
        [call(name="ns:one:a", value='"first"', ex=timedelta(seconds=7))],
        [call(name="ns:one:b", value='"second"', ex=timedelta(seconds=13))],
        [call(name="ns:two:a", value='"first"', ex=timedelta(seconds=7))],
        [call(name="ns:two:b", value='"second"', ex=timedelta(seconds=13))],
    )
    assert tuple(pipe.execute.await_count for pipe in pipes) == (1, 1, 1, 1)


@pytest.mark.asyncio
async def test_async_set_cache_pipeline_with_ttls_keeps_each_entry_ttl(monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    monkeypatch.setattr(litellm, "default_redis_ttl", 300)
    redis_cache = RedisCache(namespace="ns")
    pipe = _SetRecordingPipeline()
    client = MagicMock()
    client.pipeline = MagicMock(return_value=pipe)

    with patch.object(redis_cache, "init_async_client", return_value=client):
        await redis_cache.async_set_cache_pipeline_with_ttls(
            (("team_id:t1", {"team_id": "t1"}, 60), ("u1", {"user_id": "u1"}, 7), ("org_id:o1", {"a": 1}, None))
        )

    client.pipeline.assert_called_once_with(transaction=False)
    assert pipe.executes == 1
    assert pipe.sets == [
        ("ns:team_id:t1", '{"team_id": "t1"}', timedelta(seconds=60)),
        ("ns:u1", '{"user_id": "u1"}', timedelta(seconds=7)),
        ("ns:org_id:o1", '{"a": 1}', timedelta(seconds=300)),
    ]


class _ListPipeline:
    def __init__(self, rows: list[str]) -> None:
        self.rows = rows
        self.queued: list[tuple[str, ...]] = []

    async def __aenter__(self) -> "_ListPipeline":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def rpush(self, key: str, *values: str) -> None:
        self.queued.append(("rpush", key, *values))

    def ltrim(self, key: str, start: int, end: int) -> None:
        self.queued.append(("ltrim", key, str(start), str(end)))

    def expire(self, key: str, ttl: int) -> None:
        self.queued.append(("expire", key, str(ttl)))

    async def execute(self) -> list[object]:
        results: list[object] = []
        for op in self.queued:
            if op[0] == "rpush":
                self.rows.extend(op[2:])
                results.append(len(self.rows))
            elif op[0] == "ltrim":
                start = int(op[2])
                del self.rows[: max(len(self.rows) + start, 0) if start < 0 else start]
                results.append(True)
            else:
                results.append(True)
        return results


@pytest.mark.asyncio
async def test_async_rpush_and_trim_runs_push_and_trim_in_one_transaction(monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace="ns")
    rows = ["a", "b"]
    pipe = _ListPipeline(rows)
    client = MagicMock()
    client.pipeline = MagicMock(return_value=pipe)

    with patch.object(redis_cache, "init_async_client", return_value=client):
        pushed_len = await redis_cache.async_rpush_and_trim(key="buf", values=["c", "d"], max_len=3)

    client.pipeline.assert_called_once_with(transaction=True)
    assert pushed_len == 4
    assert rows == ["b", "c", "d"]
    assert pipe.queued == [("rpush", "ns:buf", "c", "d"), ("ltrim", "ns:buf", "-3", "-1")]


@pytest.mark.asyncio
async def test_async_rpush_and_trim_sets_ttl_in_same_transaction(monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace="ns")
    rows = ["a", "b"]
    pipe = _ListPipeline(rows)
    client = MagicMock()
    client.pipeline = MagicMock(return_value=pipe)

    with patch.object(redis_cache, "init_async_client", return_value=client):
        pushed_len = await redis_cache.async_rpush_and_trim(key="buf", values=["c", "d"], max_len=3, ttl=3600)

    client.pipeline.assert_called_once_with(transaction=True)
    assert pushed_len == 4
    assert rows == ["b", "c", "d"]
    assert pipe.queued == [
        ("rpush", "ns:buf", "c", "d"),
        ("ltrim", "ns:buf", "-3", "-1"),
        ("expire", "ns:buf", "3600"),
    ]


@pytest.mark.asyncio
async def test_async_rpush_pipeline_applies_max_len_and_ttl_and_returns_pre_trim_lengths(monkeypatch, redis_no_ping):
    from litellm.types.caching import RedisPipelineRpushOperation

    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace="ns")
    rows = ["old-1", "old-2"]
    pipe = _ListPipeline(rows)
    client = MagicMock()
    client.pipeline = MagicMock(return_value=pipe)

    with patch.object(redis_cache, "init_async_client", return_value=client):
        lengths = await redis_cache.async_rpush_pipeline(
            rpush_list=[
                RedisPipelineRpushOperation(key="buf_a", values=["new-1", "new-2"], max_len=3, ttl=7200),
                RedisPipelineRpushOperation(key="buf_b", values=["only-1"]),
            ]
        )

    assert lengths == [4, 4]
    assert pipe.queued == [
        ("rpush", "ns:buf_a", "new-1", "new-2"),
        ("ltrim", "ns:buf_a", "-3", "-1"),
        ("expire", "ns:buf_a", "7200"),
        ("rpush", "ns:buf_b", "only-1"),
    ]


def test_call_stack_info_skips_generic_cache_facade_frames():
    """A read through ``DualCache.async_get_cache`` -> ``RedisCache.async_get_cache`` used to
    report ``async_get_cache <- async_get_cache``; the chain names the code that wanted the
    read, skipping the facade verbs and the circuit-breaker guard in between."""
    from litellm.caching.redis_cache import _get_call_stack_info

    def probe():  # the RedisCache method that sets call_type
        return _get_call_stack_info()

    def async_get_cache():  # a facade's generic verb
        return probe()

    def _run_under_circuit_breaker():  # the breaker guard
        return async_get_cache()

    def _retrieve_from_cache():
        return _run_under_circuit_breaker()

    def _async_get_cache():
        return _retrieve_from_cache()

    assert _async_get_cache() == "_retrieve_from_cache <- _async_get_cache"


def test_call_stack_info_stops_at_the_event_loop():
    """Event-loop frames are not callers, so a read issued straight from a task names the
    task's coroutine alone rather than padding the chain with asyncio internals."""
    from litellm.caching.redis_cache import _get_call_stack_info

    def probe():
        return _get_call_stack_info()

    async def _lookup():
        return probe()

    assert asyncio.run(_lookup()) == "_lookup"


def test_call_stack_info_is_unknown_when_only_wrappers_are_found():
    import threading

    from litellm.caching.redis_cache import _get_call_stack_info

    def probe():
        return _get_call_stack_info()

    def wrapper():
        return probe()

    def _run_under_circuit_breaker():
        return wrapper()

    seen: list[str] = []
    worker = threading.Thread(target=lambda: seen.append(_run_under_circuit_breaker()))
    worker.start()
    worker.join()
    assert seen == ["unknown"]


def _native_probe():
    from litellm.caching.redis_cache import _get_call_stack_info

    return _get_call_stack_info()


def _settle():
    return _native_probe()


def drive():
    return _settle()


def test_call_stack_info_skips_native_execution_frames():
    """The Rust execution awaits the response-cache coroutine from ``execution._settle`` inside
    ``drive``; those frames forward every native suspension, so the chain names the code that
    started the native call instead of ``_settle <- drive``."""
    execution_globals = {"__name__": "litellm.rust_bridge.execution", "_native_probe": _native_probe}
    native_settle = types.FunctionType(_settle.__code__, execution_globals, "_settle")
    native_drive = types.FunctionType(drive.__code__, {**execution_globals, "_settle": native_settle}, "drive")

    def anthropic_messages():
        return native_drive()

    assert anthropic_messages() == "anthropic_messages <- test_call_stack_info_skips_native_execution_frames"


SENSITIVE_CACHE_KEY = "litellm:cache:customer-secret-cache-key"
SENSITIVE_CACHE_VALUE = '{"messages":[{"role":"user","content":"private customer message"}]}'


def _annotated_pipeline_error(key=SENSITIVE_CACHE_KEY, value=SENSITIVE_CACHE_VALUE):
    """The exception redis-py raises for a failed pipeline command.

    Built with redis-py's own ``annotate_exception`` rather than a hand-written
    string, so this stays honest about the message shape the library produces.
    """
    import redis.asyncio as async_redis
    from redis.exceptions import ResponseError

    pipeline = async_redis.Redis().pipeline(transaction=False)
    error = ResponseError("WRONGTYPE Operation against a key holding the wrong kind of value")
    pipeline.annotate_exception(error, 1, ("SET", key, value, "EX", "60"))
    return error


def test_the_annotation_really_does_carry_the_key_and_value():
    """Precondition: on the pinned redis-py there is something to leak.

    How much `annotate_exception` includes is a redis-py detail: the version
    `uv.lock` pins does not truncate the command at all, while later releases
    cap it. The redaction is worth having either way, so this asserts the
    premise only on a redis-py that actually exposes the value, and says so
    rather than silently passing on one that does not.
    """
    raw = str(_annotated_pipeline_error())
    if SENSITIVE_CACHE_KEY not in raw:
        import redis as _redis

        pytest.skip(f"redis-py {_redis.__version__} truncates the pipeline annotation")
    assert "private customer message" in raw


def test_redact_redis_error_drops_the_command_arguments():
    from litellm.caching.redis_cache import redact_redis_error

    redacted = redact_redis_error(_annotated_pipeline_error())

    assert SENSITIVE_CACHE_KEY not in redacted
    assert "private customer message" not in redacted
    # The parts worth keeping survive: which command, and the server's reason.
    assert "SET" in redacted
    assert "WRONGTYPE" in redacted


def test_redact_redis_error_leaves_a_plain_message_alone():
    from litellm.caching.redis_cache import redact_redis_error

    assert redact_redis_error(ValueError("OOM command not allowed")) == "OOM command not allowed"


def test_a_value_containing_the_annotation_text_cannot_shift_the_boundary():
    """The split is on the LAST separator, the one redis-py wrote."""
    from litellm.caching.redis_cache import redact_redis_error

    hostile = "x of pipeline caused error: " + SENSITIVE_CACHE_VALUE
    redacted = redact_redis_error(_annotated_pipeline_error(value=hostile))

    assert "private customer message" not in redacted


def test_log_redis_failure_redacts_the_line_it_writes(caplog):
    import logging as _logging

    from litellm.caching.redis_cache import log_redis_failure

    with caplog.at_level(_logging.ERROR, logger="LiteLLM"):
        log_redis_failure(
            verbose_logger,
            _logging.ERROR,
            "LiteLLM Redis Caching: async set_cache_pipeline() - Got exception from REDIS",
            _annotated_pipeline_error(),
        )

    assert SENSITIVE_CACHE_KEY not in caplog.text
    assert "private customer message" not in caplog.text
    assert "WRONGTYPE" in caplog.text


@pytest.mark.parametrize("chained", [False, True])
def test_log_redis_failure_redacts_traceback_and_exception_chain(
    caplog: pytest.LogCaptureFixture, chained: bool
) -> None:
    import logging

    from redis.exceptions import ResponseError

    from litellm.caching.redis_cache import log_redis_failure

    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        try:
            raise _annotated_pipeline_error()
        except ResponseError as pipeline_error:
            if chained:
                try:
                    raise RuntimeError("Redis operation failed") from pipeline_error
                except RuntimeError as wrapper:
                    log_redis_failure(verbose_logger, logging.ERROR, "Redis failed", wrapper, with_traceback=True)
            else:
                log_redis_failure(verbose_logger, logging.ERROR, "Redis failed", pipeline_error, with_traceback=True)

    assert SENSITIVE_CACHE_KEY not in caplog.text
    assert "private customer message" not in caplog.text
    assert "Traceback (most recent call last)" in caplog.text
    assert ("RuntimeError" if chained else "ResponseError") in caplog.text
    assert "Redis failed" in caplog.text


@pytest.mark.asyncio
async def test_service_failure_hook_redacts_before_telemetry():
    """Datadog/OTel must not receive the annotated command either."""
    from litellm._service_logger import ServiceLogging
    from litellm.types.services import ServiceTypes

    dd_logger = MagicMock()
    dd_logger.async_service_failure_hook = AsyncMock()
    service_logging = ServiceLogging()
    service_logging.dd_logger = dd_logger

    with patch.object(litellm, "service_callback", ["datadog"]):
        await service_logging.async_service_failure_hook(
            service=ServiceTypes.REDIS,
            duration=0.1,
            error=_annotated_pipeline_error(),
            call_type="async_set_cache_pipeline",
        )

    kwargs = dd_logger.async_service_failure_hook.call_args.kwargs
    assert SENSITIVE_CACHE_KEY not in kwargs["error"]
    assert "private customer message" not in kwargs["error"]
    assert SENSITIVE_CACHE_KEY not in kwargs["payload"].error
    assert "private customer message" not in kwargs["payload"].error


class _FormatCountingStr(str):
    format_calls = 0

    def __format__(self, spec: str) -> str:
        _FormatCountingStr.format_calls += 1
        return super().__format__(spec)


@pytest.mark.asyncio
async def test_async_set_cache_pipeline_does_not_format_cached_values_for_logging(monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache()
    pipe = _SetRecordingPipeline()
    client = MagicMock()
    client.pipeline = MagicMock(return_value=pipe)

    _FormatCountingStr.format_calls = 0
    with patch.object(redis_cache, "init_async_client", return_value=client):
        await redis_cache.async_set_cache_pipeline([("k1", _FormatCountingStr("embedding"))], ttl=60)

    assert _FormatCountingStr.format_calls == 0
    assert pipe.sets == [("k1", '"embedding"', timedelta(seconds=60))]


@pytest.mark.asyncio
async def test_async_rpush_and_trim_falls_back_to_cluster_pipeline(monkeypatch, redis_no_ping):
    from redis.exceptions import RedisClusterException

    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache()
    commands: list[tuple[str, tuple[object, ...]]] = []

    class _ClusterPipeline:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def rpush(self, key: str, *values: object):
            commands.append(("rpush", (key, *values)))
            return self

        def ltrim(self, key: str, start: int, end: int):
            commands.append(("ltrim", (key, start, end)))
            return self

        def expire(self, key: str, ttl: int):
            commands.append(("expire", (key, ttl)))
            return self

        async def execute(self) -> list[object]:
            return [4, True, True]

    cluster_client = MagicMock()
    transaction_args: list[bool] = []

    def _pipeline(transaction: bool = True):
        transaction_args.append(transaction)
        if transaction:
            raise RedisClusterException("Cluster does not support transactions")
        return _ClusterPipeline()

    cluster_client.pipeline = _pipeline

    with patch.object(redis_cache, "init_async_client", return_value=cluster_client):
        result = await redis_cache.async_rpush_and_trim(key="buf", values=("v1",), max_len=3, ttl=3600)

    assert result == 4
    assert transaction_args == [True, False]
    assert commands == [("rpush", ("buf", "v1")), ("ltrim", ("buf", -3, -1)), ("expire", ("buf", 3600))]


@pytest.mark.asyncio
async def test_async_llen_and_pipeline_return_list_lengths(monkeypatch, redis_no_ping):
    monkeypatch.setenv("REDIS_HOST", "https://my-test-host")
    redis_cache = RedisCache(namespace="ns")

    class _LlenPipeline:
        def __init__(self) -> None:
            self.keys: list[str] = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def llen(self, key: str):
            self.keys.append(key)
            return self

        async def execute(self) -> list[object]:
            return [0, 5]

    pipe = _LlenPipeline()
    client = MagicMock()
    client.llen = AsyncMock(return_value=7)
    client.pipeline = MagicMock(return_value=pipe)

    with patch.object(redis_cache, "init_async_client", return_value=client):
        single = await redis_cache.async_llen(key="k1")
        batched = await redis_cache.async_llen_pipeline(["k1", "k2"])

    assert single == 7
    client.llen.assert_awaited_once_with("ns:k1")
    assert batched == (0, 5)
    assert pipe.keys == ["ns:k1", "ns:k2"]

