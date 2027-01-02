import asyncio
import logging
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import redis
import redis.asyncio
from fakeredis import FakeRedis, FakeServer
from fakeredis.aioredis import FakeConnection
from redis.asyncio import BlockingConnectionPool

from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache, _redis_circuit_breaker_guard, _redis_circuit_breaker_guard_sync
from litellm.constants import DEFAULT_MAX_REDIS_BATCH_CACHE_SIZE
from litellm.types.caching import RedisPipelineIncrementOperation


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_refreshing_a_full_batch_throttle_preserves_other_keys(asynchronous: bool) -> None:
    redis_cache: Final = MagicMock(spec=RedisCache)
    redis_cache.batch_get_cache.return_value = {}
    redis_cache.async_batch_get_cache = AsyncMock(return_value={})
    cache: Final = DualCache(
        redis_cache=redis_cache,
        default_max_redis_batch_cache_size=3,
        default_redis_batch_cache_expiry=10,
    )

    for timestamp, keys in (
        (100.0, ("fresh", "expired")),
        (110.0, ("fresh",)),
        (111.0, ("filler",)),
        (112.0, ("expired",)),
        (112.0, ("expired",)),
        (112.0, ("fresh",)),
        (113.0, ("new",)),
        (113.0, ("fresh",)),
    ):
        with patch("litellm.caching.dual_cache.time.time", return_value=timestamp):
            result: Final = (
                await cache.async_batch_get_cache(list(keys)) if asynchronous else cache.batch_get_cache(list(keys))
            )
        assert result == [None] * len(keys)

    calls: Final = (
        redis_cache.async_batch_get_cache.call_args_list if asynchronous else redis_cache.batch_get_cache.call_args_list
    )
    assert tuple(call.args[0] if asynchronous else call.kwargs["key_list"] for call in calls) == (
        ["fresh", "expired"],
        ["fresh"],
        ["filler"],
        ["expired"],
        ["new"],
        ["fresh"],
    )


@pytest.mark.asyncio
async def test_dual_cache_async_batch_get_cache_coalesces_concurrent_redis_reads():
    dual_cache = DualCache(redis_cache=MagicMock(spec=RedisCache), default_redis_batch_cache_expiry=10)
    keys = ["shared_a", "shared_b"]
    start_gate = asyncio.Event()

    async def _mock_async_batch_get_cache(key_list, parent_otel_span=None):
        await asyncio.sleep(0.05)
        return {k: None for k in key_list}

    with patch.object(
        dual_cache.redis_cache,
        "async_batch_get_cache",
        new=AsyncMock(side_effect=_mock_async_batch_get_cache),
    ) as mock_async_batch_get_cache:

        async def worker():
            await start_gate.wait()
            return await dual_cache.async_batch_get_cache(keys=keys)

        tasks = [asyncio.create_task(worker()) for _ in range(50)]
        start_gate.set()
        await asyncio.gather(*tasks)

        assert mock_async_batch_get_cache.call_count == 1


@pytest.mark.asyncio
async def test_dual_cache_async_batch_get_cache_rolls_back_redis_reservation_on_error():
    dual_cache = DualCache(redis_cache=MagicMock(spec=RedisCache), default_redis_batch_cache_expiry=10)
    keys = ["shared_a", "shared_b"]

    with patch.object(
        dual_cache.redis_cache,
        "async_batch_get_cache",
        new=AsyncMock(side_effect=RuntimeError("redis unavailable")),
    ) as mock_async_batch_get_cache:
        first_result = await dual_cache.async_batch_get_cache(keys=keys)
        second_result = await dual_cache.async_batch_get_cache(keys=keys)

        assert first_result is None
        assert second_result is None
        assert mock_async_batch_get_cache.call_count == 2
        assert "shared_a" not in dual_cache.last_redis_batch_access_time
        assert "shared_b" not in dual_cache.last_redis_batch_access_time


def _redis_mock_for_sync_batch(redis_result: dict) -> MagicMock:
    mock_redis = MagicMock(spec=RedisCache)
    mock_redis.batch_get_cache.return_value = redis_result
    return mock_redis


def _assert_sync_batch_used_blocking_client(dual_cache: DualCache, mock_redis: MagicMock) -> None:
    with patch("asyncio.new_event_loop", side_effect=AssertionError("sync path must not create an event loop")):
        result = dual_cache.batch_get_cache(keys=["lit6729_key"])

    assert result == ["redis_value"]
    mock_redis.batch_get_cache.assert_called_once_with(key_list=["lit6729_key"], parent_otel_span=None)
    mock_redis.async_batch_get_cache.assert_not_called()
    mock_redis.init_async_client.assert_not_called()
    assert dual_cache.in_memory_cache.get_cache("lit6729_key") == "redis_value"


@pytest.mark.asyncio
async def test_dual_cache_batch_get_cache_uses_sync_redis_client_inside_running_loop():
    """
    Regression test for LIT-6729: sync batch_get_cache ran async_batch_get_cache on a
    throwaway event loop, reusing an async Redis client created on another loop and
    corrupting its connection pool. The sync path must use the blocking client, never
    the async one, and never create an event loop, even when called from a coroutine
    (e.g. async_raise_no_deployment_exception -> get_min_cooldown).
    """
    mock_redis = _redis_mock_for_sync_batch({"lit6729_key": "redis_value"})
    dual_cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=mock_redis)

    _assert_sync_batch_used_blocking_client(dual_cache, mock_redis)


def test_dual_cache_batch_get_cache_uses_sync_redis_client_without_running_loop():
    mock_redis = _redis_mock_for_sync_batch({"lit6729_key": "redis_value"})
    dual_cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=mock_redis)

    _assert_sync_batch_used_blocking_client(dual_cache, mock_redis)


def test_dual_cache_batch_get_cache_only_reads_missing_keys_from_redis():
    mock_redis = _redis_mock_for_sync_batch({"miss_key": "from_redis"})
    dual_cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=mock_redis)
    dual_cache.in_memory_cache.set_cache("hit_key", "from_memory")

    result = dual_cache.batch_get_cache(keys=["hit_key", "miss_key"])

    assert result == ["from_memory", "from_redis"]
    mock_redis.batch_get_cache.assert_called_once_with(key_list=["miss_key"], parent_otel_span=None)


def test_dual_cache_batch_get_cache_throttles_repeat_redis_reads():
    mock_redis = _redis_mock_for_sync_batch({"absent_key": None})
    dual_cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=mock_redis, default_redis_batch_cache_expiry=10)

    first = dual_cache.batch_get_cache(keys=["absent_key"])
    second = dual_cache.batch_get_cache(keys=["absent_key"])

    assert first == [None]
    assert second == [None]
    mock_redis.batch_get_cache.assert_called_once()


def test_dual_cache_batch_get_cache_rolls_back_redis_reservation_on_error():
    mock_redis = MagicMock(spec=RedisCache)
    mock_redis.batch_get_cache.side_effect = RuntimeError("redis unavailable")
    dual_cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=mock_redis, default_redis_batch_cache_expiry=10)

    first_result = dual_cache.batch_get_cache(keys=["shared_a"])
    second_result = dual_cache.batch_get_cache(keys=["shared_a"])

    assert first_result is None
    assert second_result is None
    assert mock_redis.batch_get_cache.call_count == 2
    assert "shared_a" not in dual_cache.last_redis_batch_access_time


def test_dual_cache_batch_get_cache_returns_memory_only_when_redis_read_is_throttled():
    mock_redis = _redis_mock_for_sync_batch({"throttled_key": "redis_value"})
    dual_cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=mock_redis, default_redis_batch_cache_expiry=10)
    dual_cache.last_redis_batch_access_time["throttled_key"] = time.time()

    result = dual_cache.batch_get_cache(keys=["throttled_key"])

    assert result == [None]
    mock_redis.batch_get_cache.assert_not_called()


def test_dual_cache_sync_batch_redis_backfill_injects_default_in_memory_ttl():
    """Sync batch_get_cache's Redis-to-memory backfill must honor
    default_in_memory_ttl, same as the async path."""
    in_memory_cache = InMemoryCache(default_ttl=600)
    mock_redis = _redis_mock_for_sync_batch({"batch_backfill_key": "redis_value"})
    dual_cache = DualCache(
        in_memory_cache=in_memory_cache,
        redis_cache=mock_redis,
        default_in_memory_ttl=60,
    )

    before = time.time()
    result = dual_cache.batch_get_cache(keys=["batch_backfill_key"])
    after = time.time()

    assert result == ["redis_value"]
    expiry = in_memory_cache.ttl_dict["batch_backfill_key"]
    assert expiry >= before + 60
    assert expiry <= after + 60


def test_dual_cache_batch_get_cache_forwards_explicit_ttl_to_backfill():
    """An explicit ttl kwarg must reach the in-memory backfill flat, not nested
    under a 'kwargs' key the way the old locals()-forwarding path sent it."""
    in_memory_cache = InMemoryCache(default_ttl=600)
    mock_redis = _redis_mock_for_sync_batch({"explicit_ttl_key": "redis_value"})
    dual_cache = DualCache(in_memory_cache=in_memory_cache, redis_cache=mock_redis)

    before = time.time()
    result = dual_cache.batch_get_cache(keys=["explicit_ttl_key"], ttl=5)
    after = time.time()

    assert result == ["redis_value"]
    expiry = in_memory_cache.ttl_dict["explicit_ttl_key"]
    assert expiry >= before + 5
    assert expiry <= after + 5


@pytest.mark.asyncio
async def test_dual_cache_async_set_cache_injects_default_in_memory_ttl():
    """
    Test that async_set_cache injects default_in_memory_ttl into kwargs
    when no explicit ttl is provided, matching the sync set_cache behavior.

    Regression test for: async_set_cache was missing the TTL injection that
    sync set_cache has, causing InMemoryCache to use its own default_ttl (600s)
    instead of DualCache's default_in_memory_ttl.
    """
    in_memory_cache = InMemoryCache(default_ttl=600)
    dual_cache = DualCache(
        in_memory_cache=in_memory_cache,
        default_in_memory_ttl=60,
    )

    before = time.time()
    await dual_cache.async_set_cache(key="test_key", value="test_value")
    after = time.time()

    # The TTL stored should reflect default_in_memory_ttl (60s), not
    # InMemoryCache's default_ttl (600s)
    expiry = in_memory_cache.ttl_dict["test_key"]
    assert expiry >= before + 60
    assert expiry <= after + 60


@pytest.mark.asyncio
async def test_dual_cache_redis_backfill_injects_default_in_memory_ttl():
    """
    A Redis-hit backfill into the in-memory tier must honor
    default_in_memory_ttl the same way the write paths do. Without it, the
    backfilled entry falls to InMemoryCache's own default_ttl (600s), so a
    replica that primed a management object (e.g. a virtual key's auth blob)
    from Redis keeps serving it for 10 minutes after the object was updated
    and invalidated, instead of re-reading within the configured TTL.
    """
    in_memory_cache = InMemoryCache(default_ttl=600)
    redis_cache = MagicMock()
    redis_cache.async_get_cache = AsyncMock(return_value="redis_value")
    dual_cache = DualCache(
        in_memory_cache=in_memory_cache,
        redis_cache=redis_cache,
        default_in_memory_ttl=60,
    )

    before = time.time()
    result = await dual_cache.async_get_cache(key="backfill_key")
    after = time.time()

    assert result == "redis_value"
    expiry = in_memory_cache.ttl_dict["backfill_key"]
    assert expiry >= before + 60
    assert expiry <= after + 60


@pytest.mark.asyncio
async def test_dual_cache_batch_redis_backfill_injects_default_in_memory_ttl():
    """async_batch_get_cache's Redis-to-memory backfill must honor
    default_in_memory_ttl, same as the single-key path."""
    in_memory_cache = InMemoryCache(default_ttl=600)
    mock_redis = MagicMock(spec=RedisCache)
    mock_redis.async_batch_get_cache = AsyncMock(return_value={"batch_backfill_key": "redis_value"})
    dual_cache = DualCache(
        in_memory_cache=in_memory_cache,
        redis_cache=mock_redis,
        default_in_memory_ttl=60,
    )

    before = time.time()
    result = await dual_cache.async_batch_get_cache(keys=["batch_backfill_key"])
    after = time.time()

    assert result == ["redis_value"]
    expiry = in_memory_cache.ttl_dict["batch_backfill_key"]
    assert expiry >= before + 60
    assert expiry <= after + 60


@pytest.mark.asyncio
async def test_dual_cache_async_set_cache_respects_explicit_ttl():
    """
    Test that async_set_cache does NOT override an explicitly provided ttl.
    """
    in_memory_cache = InMemoryCache(default_ttl=600)
    dual_cache = DualCache(
        in_memory_cache=in_memory_cache,
        default_in_memory_ttl=60,
    )

    before = time.time()
    await dual_cache.async_set_cache(key="test_key", value="test_value", ttl=30)
    after = time.time()

    # The explicit ttl=30 should be used, not default_in_memory_ttl (60)
    expiry = in_memory_cache.ttl_dict["test_key"]
    assert expiry >= before + 30
    assert expiry <= after + 30


@pytest.mark.asyncio
async def test_dual_cache_async_set_cache_pipeline_injects_default_in_memory_ttl():
    """
    Test that async_set_cache_pipeline injects default_in_memory_ttl into kwargs
    when no explicit ttl is provided.
    """
    in_memory_cache = InMemoryCache(default_ttl=600)
    dual_cache = DualCache(
        in_memory_cache=in_memory_cache,
        default_in_memory_ttl=60,
    )

    cache_list = [("key_a", "value_a"), ("key_b", "value_b")]

    before = time.time()
    await dual_cache.async_set_cache_pipeline(cache_list=cache_list)
    after = time.time()

    for key in ["key_a", "key_b"]:
        expiry = in_memory_cache.ttl_dict[key]
        assert expiry >= before + 60
        assert expiry <= after + 60


@pytest.mark.asyncio
async def test_dual_cache_sync_and_async_set_cache_use_same_ttl():
    """
    Test that sync set_cache and async async_set_cache produce the same TTL
    when no explicit ttl is provided, ensuring parity between the two paths.
    """
    in_memory_sync = InMemoryCache(default_ttl=600)
    dual_cache_sync = DualCache(
        in_memory_cache=in_memory_sync,
        default_in_memory_ttl=60,
    )

    in_memory_async = InMemoryCache(default_ttl=600)
    dual_cache_async = DualCache(
        in_memory_cache=in_memory_async,
        default_in_memory_ttl=60,
    )

    dual_cache_sync.set_cache(key="test_key", value="test_value")
    await dual_cache_async.async_set_cache(key="test_key", value="test_value")

    sync_expiry = in_memory_sync.ttl_dict["test_key"]
    async_expiry = in_memory_async.ttl_dict["test_key"]

    # Both should use default_in_memory_ttl=60, so their expiry times
    # should be within a small tolerance of each other
    assert abs(sync_expiry - async_expiry) < 1.0


@pytest.mark.asyncio
async def test_circuit_breaker_open_skips_redis():
    """When circuit is open, the guard decorator raises immediately without calling the method."""

    class FakeRedis(_OpenBreakerRedis):
        def __init__(self):
            super().__init__()
            self.call_count = 0

        @_redis_circuit_breaker_guard
        async def do_thing(self):
            self.call_count += 1
            return "result"

    fr = FakeRedis()
    with pytest.raises(Exception, match="circuit breaker is open"):
        await fr.do_thing()

    assert fr.call_count == 0  # method body never executed


@pytest.mark.asyncio
async def test_circuit_breaker_disabled_guard_always_calls_method():
    """A disabled breaker lets every guarded call through, even after failures."""

    class FakeRedis:
        def __init__(self):
            self._health = None
            self.call_count = 0

        def _admit_async_call(self, call):
            return call()

        @_redis_circuit_breaker_guard
        async def boom(self):
            self.call_count += 1
            raise RuntimeError("redis down")

    fr = FakeRedis()
    for _ in range(5):
        with pytest.raises(RuntimeError, match="redis down"):
            await fr.boom()

    # Every call reached the method body; the breaker never short-circuited.
    assert fr.call_count == 5


@pytest.mark.asyncio
async def test_async_increment_cache_returns_none_when_no_in_memory_cache_and_redis_fails():
    """
    Regression test: when in_memory_cache is None and Redis fails, async_increment_cache
    must return None — not the raw increment delta — to avoid silently miscalculating
    rate-limit counters.
    """
    dc = DualCache()
    dc.in_memory_cache = None  # type: ignore[assignment]  # constructor always creates InMemoryCache, so null it manually
    dc.redis_cache = MagicMock()
    dc.redis_cache.async_increment = AsyncMock(side_effect=Exception("redis down"))

    result = await dc.async_increment_cache("rpm:model:14-05", 1.0, ttl=60)

    assert result is None, (
        f"Expected None when in_memory_cache is absent and Redis fails, got {result!r}. "
        "Returning the delta (1.0) would silently miscalculate rate-limit counters."
    )


def test_dual_cache_late_attach_redis_wires_writes_and_ttl_sync():
    """
    Typical lazy startup (sync): DualCache runs with in-memory only, then Redis
    becomes available and is attached. New writes must reach Redis; keys written
    before attach are not backfilled. Optional default_redis_ttl is applied on attach.
    """
    in_memory = InMemoryCache()
    dual_cache = DualCache(in_memory_cache=in_memory, redis_cache=None)

    mock_redis = MagicMock()
    mock_redis.set_cache = MagicMock()
    mock_redis.async_set_cache = AsyncMock()

    key_before = f"before_attach_{uuid.uuid4()}"
    val_before = {"phase": "memory_only"}
    dual_cache.set_cache(key_before, val_before)

    assert in_memory.get_cache(key_before) == val_before

    dual_cache.attach_redis_cache(mock_redis, default_redis_ttl=99.0)
    assert dual_cache.redis_cache is mock_redis
    assert dual_cache.default_redis_ttl == 99.0

    mock_redis.set_cache.assert_not_called()

    key_after = f"after_attach_{uuid.uuid4()}"
    val_after = {"phase": "memory_and_redis"}
    dual_cache.set_cache(key_after, val_after)
    mock_redis.set_cache.assert_called_once()
    assert mock_redis.set_cache.call_args[0][:2] == (key_after, val_after)

    assert in_memory.get_cache(key_after) == val_after


@pytest.mark.asyncio
async def test_dual_cache_late_attach_redis_wires_writes_and_ttl_async():
    """
    Typical lazy startup (async): DualCache runs with in-memory only, then Redis
    becomes available and is attached. New writes must reach Redis; keys written
    before attach are not backfilled. Optional default_redis_ttl is applied on attach.
    """
    in_memory = InMemoryCache()
    dual_cache = DualCache(in_memory_cache=in_memory, redis_cache=None)

    mock_redis = MagicMock()
    mock_redis.set_cache = MagicMock()
    mock_redis.async_set_cache = AsyncMock()

    key_before = f"before_attach_{uuid.uuid4()}"
    val_before = {"phase": "memory_only"}
    await dual_cache.async_set_cache(key_before, val_before)

    assert in_memory.get_cache(key_before) == val_before

    dual_cache.attach_redis_cache(mock_redis, default_redis_ttl=99.0)
    assert dual_cache.redis_cache is mock_redis
    assert dual_cache.default_redis_ttl == 99.0

    mock_redis.async_set_cache.assert_not_called()

    key_after = f"after_attach_{uuid.uuid4()}"
    val_after = {"phase": "memory_and_redis"}
    await dual_cache.async_set_cache(key_after, val_after)
    mock_redis.async_set_cache.assert_called_once()
    assert mock_redis.async_set_cache.call_args[0][:2] == (key_after, val_after)

    assert in_memory.get_cache(key_after) == val_after


class _BreakerOpenedLog(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.seen: Final = threading.Event()

    def emit(self, record: logging.LogRecord) -> None:
        if "circuit breaker OPENED" in record.getMessage():
            self.seen.set()


class _OpenBreakerRedis:
    def __init__(self) -> None:
        from litellm._service_logger import ServiceLogging
        from litellm.caching.redis_cache import RedisHealth
        from litellm.redis.store_settings import RedisBreakerSettings
        from litellm.rust_bridge._rust import RedisBreaker

        breaker: Final = RedisBreaker(
            RedisBreakerSettings(failure_threshold=1, recovery_timeout=60.0, timeout_min_duration=5.0)
        )
        opened: Final = _BreakerOpenedLog()
        root_logger: Final = logging.getLogger()
        # appended after caplog's handler on the root logger, so caplog already holds the record when this fires
        root_logger.addHandler(opened)
        try:
            breaker.record_failure(False)
            assert opened.seen.wait(timeout=30), "the breaker never logged that it opened"
        finally:
            root_logger.removeHandler(opened)
        self._health = RedisHealth(breaker, ServiceLogging())

    @_redis_circuit_breaker_guard
    async def async_get_cache(self, key, **kwargs):
        raise AssertionError("never reached")

    @_redis_circuit_breaker_guard
    async def async_batch_get_cache(self, key_list, **kwargs):
        raise AssertionError("never reached")

    @_redis_circuit_breaker_guard
    async def async_set_cache(self, key, value, **kwargs):
        raise AssertionError("never reached")

    @_redis_circuit_breaker_guard
    async def async_set_cache_pipeline(self, cache_list, **kwargs):
        raise AssertionError("never reached")

    @_redis_circuit_breaker_guard
    async def async_increment_pipeline(self, increment_list, **kwargs):
        raise AssertionError("never reached")

    @_redis_circuit_breaker_guard
    async def async_increment(self, key, value, **kwargs):
        raise AssertionError("never reached")

    @_redis_circuit_breaker_guard_sync
    def get_cache(self, key, **kwargs):
        raise AssertionError("never reached")

    @_redis_circuit_breaker_guard_sync
    def batch_get_cache(self, key_list, **kwargs):
        raise AssertionError("never reached")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        lambda cache: cache.async_get_cache("k"),
        lambda cache: cache.async_batch_get_cache(["k1", "k2"]),
        lambda cache: cache.async_set_cache("k", "v"),
        lambda cache: cache.async_set_cache_pipeline([("k", "v")]),
        lambda cache: cache.async_increment_cache_pipeline(
            increment_list=[RedisPipelineIncrementOperation(key="k", increment_value=1.0, ttl=60)]
        ),
        lambda cache: cache.async_increment_cache("k", 1.0),
    ],
    ids=["get", "batch_get", "set", "set_pipeline", "increment_pipeline", "increment"],
)
async def test_an_open_circuit_breaker_is_not_an_error_per_request(caplog, call):
    cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=_OpenBreakerRedis())  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    caplog.clear()

    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        await call(cache)

    assert [record.levelno for record in caplog.records if record.levelno >= logging.WARNING] == []
    assert any("circuit breaker is open" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    "call",
    [lambda cache: cache.get_cache("k"), lambda cache: cache.batch_get_cache(["k1", "k2"])],
    ids=["get", "batch_get"],
)
def test_an_open_circuit_breaker_is_not_an_error_per_sync_request(caplog, call):
    cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=_OpenBreakerRedis())  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    caplog.clear()

    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        call(cache)

    assert [record.levelno for record in caplog.records if record.levelno >= logging.WARNING] == []
    assert any("circuit breaker is open" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_a_real_redis_failure_still_logs_an_error(caplog):
    class _BrokenRedis:
        async def async_get_cache(self, key, **kwargs):
            raise ConnectionError("redis is down")

    cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=_BrokenRedis())  # pyright: ignore[reportArgumentType]  # duck-typed Redis double

    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        assert await cache.async_get_cache("k") is None

    errors = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert [record.getMessage() for record in errors] == ["LiteLLM Cache: exception in async_get_cache: redis is down"]
    assert errors[0].exc_info is not None


def _dual_cache_with_open_breaker_and_a_memory_hit() -> DualCache:
    in_memory = InMemoryCache()
    in_memory.set_cache("k1", "v1")
    return DualCache(in_memory_cache=in_memory, redis_cache=_OpenBreakerRedis(), default_redis_batch_cache_expiry=10)  # pyright: ignore[reportArgumentType]  # duck-typed Redis double


def test_open_breaker_keeps_sync_batch_read_memory_hits_and_releases_reservations():
    """A refused Redis batch read must still answer with the in-memory hits and hold no reservation.

    The refusal was logged and turned into a bare None, so a caller lost its in-memory hits
    for as long as the breaker stayed open, and the reserved keys stayed throttled until
    the batch expiry passed even though nothing was ever read for them.
    """
    cache = _dual_cache_with_open_breaker_and_a_memory_hit()

    assert list(cache.batch_get_cache(["k1", "k2"])) == ["v1", None]
    assert "k2" not in cache.last_redis_batch_access_time


@pytest.mark.asyncio
async def test_open_breaker_keeps_async_batch_read_memory_hits_and_releases_reservations():
    cache = _dual_cache_with_open_breaker_and_a_memory_hit()

    assert list(await cache.async_batch_get_cache(["k1", "k2"])) == ["v1", None]
    assert "k2" not in cache.last_redis_batch_access_time


@pytest.mark.asyncio
async def test_redis_timeouts_falling_back_to_memory_log_once_per_interval(caplog, monkeypatch):
    """The first fallback WARNING of a timeout streak logs, the rest stay at DEBUG until the summary."""
    from redis.exceptions import TimeoutError as RedisTimeoutError

    from litellm.caching import redis_cache as redis_cache_module
    from litellm.caching.redis_cache import RedisTimeoutLogThrottle

    clock = MagicMock(return_value=1_000.0)
    monkeypatch.setattr(
        redis_cache_module, "redis_timeout_log_throttle", RedisTimeoutLogThrottle(interval=5.0, clock=clock)
    )

    class _TimingOutRedis:
        async def async_increment_pipeline(self, increment_list, **kwargs):
            raise RedisTimeoutError("Timeout reading from 127.0.0.1:6379")

        async def async_increment(self, key, value, **kwargs):
            raise RedisTimeoutError("Timeout reading from 127.0.0.1:6379")

    cache = DualCache(
        in_memory_cache=InMemoryCache(),
        redis_cache=_TimingOutRedis(),  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    )
    increments = [RedisPipelineIncrementOperation(key="k", increment_value=1.0, ttl=60)]

    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        for _ in range(100):
            await cache.async_increment_cache_pipeline(increment_list=increments)
            await cache.async_increment_cache("k", 1.0)

    visible = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert [(r.levelno, r.getMessage()) for r in visible] == [
        (
            logging.WARNING,
            "Redis async_increment_cache_pipeline failed, falling back to in-memory result:"
            " Timeout reading from 127.0.0.1:6379",
        )
    ]
    assert visible[0].filename == "dual_cache.py"
    assert sum("Timeout reading from" in r.getMessage() for r in caplog.records) == 200

    caplog.clear()
    clock.return_value += 5.0
    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        await cache.async_increment_cache("k", 1.0)
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (
            logging.WARNING,
            "Redis async_increment_cache failed, falling back to in-memory result: Timeout reading from 127.0.0.1:6379"
            " (199 more Redis timeouts since the previous Redis timeout line were logged at DEBUG)",
        )
    ]


@pytest.mark.asyncio
async def test_async_delete_cache_keys_drops_memory_and_chunks_redis():
    """Batch delete clears both layers, and chunks Redis so one caller's large
    key list cannot become a single oversized DELETE command."""
    redis_cache = MagicMock(spec=RedisCache)
    redis_cache.delete_cache_keys = AsyncMock()
    dual_cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis_cache)
    keys = [f"key-{i}" for i in range(DEFAULT_MAX_REDIS_BATCH_CACHE_SIZE + 7)]
    for key in keys:
        dual_cache.in_memory_cache.set_cache(key=key, value=1)

    await dual_cache.async_delete_cache_keys(keys)

    assert all(dual_cache.in_memory_cache.get_cache(key=key) is None for key in keys)
    sent = [call.args[0] for call in redis_cache.delete_cache_keys.await_args_list]
    assert [len(chunk) for chunk in sent] == [DEFAULT_MAX_REDIS_BATCH_CACHE_SIZE, 7]
    assert [key for chunk in sent for key in chunk] == keys


@pytest.mark.asyncio
async def test_async_delete_cache_keys_on_empty_list_touches_no_backend():
    """An empty page must not reach Redis: DELETE with no arguments is an error."""
    redis_cache = MagicMock(spec=RedisCache)
    redis_cache.delete_cache_keys = AsyncMock()
    dual_cache = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis_cache)

    await dual_cache.async_delete_cache_keys([])

    redis_cache.delete_cache_keys.assert_not_awaited()


def _recording_redis(values: dict) -> MagicMock:
    redis = MagicMock(spec=RedisCache)
    redis.async_batch_get_cache = AsyncMock(
        side_effect=lambda key_list, parent_otel_span=None: {key: values.get(key) for key in key_list}
    )
    return redis


@pytest.mark.asyncio
async def test_shared_batch_read_issues_one_mget_for_two_caches_and_backfills_each_one_separately():
    redis = _recording_redis({"a1": 1, "b2": "x"})
    first = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis, default_redis_batch_cache_expiry=10)
    second = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis, default_redis_batch_cache_expiry=10)

    results = await DualCache.async_batch_get_cache_shared([(first, ["a1", "a2"]), (second, ["b1", "b2"])])

    assert results == [[1, None], [None, "x"]]
    assert redis.async_batch_get_cache.await_count == 1
    assert redis.async_batch_get_cache.await_args.args[0] == ["a1", "a2", "b1", "b2"]
    assert first.in_memory_cache.get_cache("a1") == 1
    assert second.in_memory_cache.get_cache("b2") == "x"
    assert first.in_memory_cache.get_cache("b2") is None, "backfill leaked into the other cache"


@pytest.mark.asyncio
async def test_shared_batch_read_serves_memory_hits_and_throttles_like_the_separate_reads():
    redis = _recording_redis({"a2": 2, "b1": 3})
    first = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis, default_redis_batch_cache_expiry=10)
    first.in_memory_cache.set_cache("a1", 5)
    second = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis, default_redis_batch_cache_expiry=10)
    second.in_memory_cache.set_cache("b1", 3)

    results = await DualCache.async_batch_get_cache_shared([(first, ["a1", "a2"]), (second, ["b1"])])

    assert results == [[5, 2], [3]]
    assert redis.async_batch_get_cache.await_args.args[0] == ["a2"], "memory hits must not hit Redis"

    first.in_memory_cache.delete_cache("a2")
    results = await DualCache.async_batch_get_cache_shared([(first, ["a1", "a2"]), (second, ["b1"])])

    assert results == [[5, None], [3]]
    assert redis.async_batch_get_cache.await_count == 1, "a2 was read within the batch expiry, so it is throttled"


@pytest.mark.asyncio
async def test_shared_batch_read_failure_degrades_exactly_like_two_failed_reads():
    redis = MagicMock(spec=RedisCache)
    redis.async_batch_get_cache = AsyncMock(side_effect=ConnectionError("redis unavailable"))
    first = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis, default_redis_batch_cache_expiry=10)
    second = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis, default_redis_batch_cache_expiry=10)
    third = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis, default_redis_batch_cache_expiry=10)
    third.in_memory_cache.set_cache("c1", "memory")

    shared = await DualCache.async_batch_get_cache_shared([(first, ["a1"]), (second, ["b1"]), (third, ["c1"])])
    separate = [
        await first.async_batch_get_cache(keys=["a1"]),
        await second.async_batch_get_cache(keys=["b1"]),
        await third.async_batch_get_cache(keys=["c1"]),
    ]

    assert shared == separate == [None, None, ["memory"]]
    assert "a1" not in first.last_redis_batch_access_time
    assert "b1" not in second.last_redis_batch_access_time


@pytest.mark.asyncio
async def test_shared_batch_read_with_an_open_breaker_keeps_memory_hits_and_releases_reservations():
    first = _dual_cache_with_open_breaker_and_a_memory_hit()
    second = DualCache(
        in_memory_cache=InMemoryCache(), redis_cache=first.redis_cache, default_redis_batch_cache_expiry=10
    )

    results = await DualCache.async_batch_get_cache_shared([(first, ["k1", "k2"]), (second, ["k3"])])

    assert results == [["v1", None], [None]]
    assert "k2" not in first.last_redis_batch_access_time
    assert "k3" not in second.last_redis_batch_access_time


@pytest.mark.asyncio
async def test_shared_batch_read_falls_back_to_a_caches_own_read_when_its_redis_client_differs():
    first_redis = _recording_redis({"a1": 1})
    second_redis = _recording_redis({"b1": 2})
    first = DualCache(in_memory_cache=InMemoryCache(), redis_cache=first_redis, default_redis_batch_cache_expiry=10)
    second = DualCache(in_memory_cache=InMemoryCache(), redis_cache=second_redis, default_redis_batch_cache_expiry=10)
    memory_only = DualCache(in_memory_cache=InMemoryCache(), redis_cache=None)
    memory_only.in_memory_cache.set_cache("m1", "m")

    results = await DualCache.async_batch_get_cache_shared(
        [(first, ["a1"]), (second, ["b1"]), (memory_only, ["m1", "m2"])]
    )

    assert results == [[1], [2], ["m", None]]
    assert first_redis.async_batch_get_cache.await_args.args[0] == ["a1"]
    assert second_redis.async_batch_get_cache.await_args.args[0] == ["b1"]


@pytest.mark.asyncio
async def test_shared_batch_read_keeps_a_caches_own_tier_failure_to_itself_like_the_separate_read():
    redis = _recording_redis({"a1": 1, "b1": 2, "c1": 3})
    broken_memory_read = DualCache(
        in_memory_cache=InMemoryCache(), redis_cache=redis, default_redis_batch_cache_expiry=10
    )
    broken_memory_read.in_memory_cache.async_batch_get_cache = AsyncMock(side_effect=RuntimeError("memory read"))
    broken_backfill = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis, default_redis_batch_cache_expiry=10)
    broken_backfill.in_memory_cache.async_set_cache = AsyncMock(side_effect=RuntimeError("memory write"))
    healthy = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis, default_redis_batch_cache_expiry=10)

    shared = await DualCache.async_batch_get_cache_shared(
        [(broken_memory_read, ["a1"]), (broken_backfill, ["b1"]), (healthy, ["c1"])]
    )
    broken_backfill.last_redis_batch_access_time.clear()
    separate = [
        await broken_memory_read.async_batch_get_cache(keys=["a1"]),
        await broken_backfill.async_batch_get_cache(keys=["b1"]),
        await healthy.async_batch_get_cache(keys=["c1"]),
    ]

    assert shared == separate == [None, None, [3]]
    assert redis.async_batch_get_cache.await_args_list[0].args[0] == ["b1", "c1"]


def _write_through_dual_cache() -> tuple[DualCache, MagicMock]:
    redis_cache: Final = MagicMock(spec=RedisCache)
    return DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis_cache), redis_cache


@pytest.mark.asyncio
async def test_a_written_value_is_read_back_from_memory_without_a_redis_read():
    dual_cache, redis_cache = _write_through_dual_cache()

    dual_cache.set_cache("sync-key", {"v": 1})
    await dual_cache.async_set_cache("async-key", {"v": 2})

    assert dual_cache.get_cache("sync-key") == {"v": 1}
    assert await dual_cache.async_get_cache("async-key") == {"v": 2}
    redis_cache.set_cache.assert_called_once()
    redis_cache.async_set_cache.assert_awaited_once()
    redis_cache.get_cache.assert_not_called()
    redis_cache.async_get_cache.assert_not_called()


@pytest.mark.asyncio
async def test_local_only_reads_and_writes_never_reach_redis():
    dual_cache, redis_cache = _write_through_dual_cache()

    dual_cache.set_cache("sync-key", "sync", local_only=True)
    await dual_cache.async_set_cache("async-key", "async", local_only=True)

    assert dual_cache.get_cache("sync-key", local_only=True) == "sync"
    assert await dual_cache.async_get_cache("async-key", local_only=True) == "async"
    assert dual_cache.get_cache("missing", local_only=True) is None
    assert await dual_cache.async_get_cache("missing", local_only=True) is None
    redis_cache.set_cache.assert_not_called()
    redis_cache.async_set_cache.assert_not_called()
    redis_cache.get_cache.assert_not_called()
    redis_cache.async_get_cache.assert_not_called()


@pytest.mark.asyncio
async def test_batch_reads_of_written_keys_are_served_from_memory():
    dual_cache, redis_cache = _write_through_dual_cache()
    entries: Final = (("a", {"v": "a"}), ("b", {"v": "b"}), ("c", {"v": "c"}))

    await dual_cache.async_set_cache_pipeline(entries)
    dual_cache.set_cache("d", {"v": "d"})

    assert await dual_cache.async_batch_get_cache(["a", "b", "c"]) == [{"v": "a"}, {"v": "b"}, {"v": "c"}]
    assert dual_cache.batch_get_cache(["d"], parent_otel_span=None) == [{"v": "d"}]
    redis_cache.async_set_cache_pipeline.assert_awaited_once()
    redis_cache.async_batch_get_cache.assert_not_called()
    redis_cache.batch_get_cache.assert_not_called()


@pytest.mark.asyncio
async def test_local_only_increments_count_in_memory_without_touching_redis():
    dual_cache, redis_cache = _write_through_dual_cache()

    assert dual_cache.increment_cache("sync-counter", 2, local_only=True) == 2
    assert dual_cache.increment_cache("sync-counter", 3, local_only=True) == 5
    assert await dual_cache.async_increment_cache("async-counter", 4, local_only=True) == 4
    redis_cache.increment_cache.assert_not_called()
    redis_cache.async_increment.assert_not_called()


@pytest.mark.asyncio
async def test_set_members_added_through_the_dual_cache_are_read_from_memory():
    dual_cache, redis_cache = _write_through_dual_cache()

    await dual_cache.async_set_cache_sadd("members", ["value1", "value2", "value3"])

    assert set(await dual_cache.async_get_cache("members")) == {"value1", "value2", "value3"}
    redis_cache.async_set_cache_sadd.assert_awaited_once()
    redis_cache.async_get_cache.assert_not_called()


def test_the_batch_read_throttle_tracks_at_least_the_default_number_of_keys():
    assert DualCache().last_redis_batch_access_time.max_size >= DEFAULT_MAX_REDIS_BATCH_CACHE_SIZE


@pytest.mark.asyncio
async def test_async_batch_reads_of_missing_keys_hit_redis_once_per_expiry_window():
    redis_cache: Final = MagicMock(spec=RedisCache)
    keys: Final = ["miss-a", "miss-b", "miss-c"]
    redis_cache.async_batch_get_cache = AsyncMock(return_value=dict.fromkeys(keys))
    dual_cache: Final = DualCache(
        in_memory_cache=InMemoryCache(), redis_cache=redis_cache, default_redis_batch_cache_expiry=60
    )

    await dual_cache.async_batch_get_cache(keys)
    await dual_cache.async_batch_get_cache(keys)
    assert redis_cache.async_batch_get_cache.await_count == 1
    assert all(key in dual_cache.last_redis_batch_access_time for key in keys)

    dual_cache.last_redis_batch_access_time.update({key: time.time() - 61 for key in keys})
    await dual_cache.async_batch_get_cache(keys)
    assert redis_cache.async_batch_get_cache.await_count == 2


class _FormatCountingValue:
    def __init__(self) -> None:
        self.format_calls = 0

    def __repr__(self) -> str:
        self.format_calls += 1
        return "formatted-cached-value"

    __str__ = __repr__


@pytest.mark.asyncio
async def test_dual_cache_does_not_format_cached_values_when_verbose_is_off(monkeypatch, capsys):
    from litellm import _logging

    monkeypatch.setattr(_logging, "set_verbose", False)
    value: Final = _FormatCountingValue()
    cache: Final = DualCache(in_memory_cache=InMemoryCache())

    await cache.async_set_cache("k", value)
    assert await cache.async_get_cache("k") is value
    assert cache.get_cache("k") is value

    assert value.format_calls == 0
    assert "formatted-cached-value" not in capsys.readouterr().out


@pytest.mark.asyncio
async def test_dual_cache_debug_output_still_includes_cached_values_when_verbose_is_on(monkeypatch, capsys):
    from litellm import _logging

    monkeypatch.setattr(_logging, "set_verbose", True)
    value: Final = _FormatCountingValue()
    cache: Final = DualCache(in_memory_cache=InMemoryCache())

    await cache.async_set_cache("k", value)
    await cache.async_set_cache_pipeline([("k2", value)])
    await cache.async_get_cache("k")
    cache.get_cache("k")

    out: Final = capsys.readouterr().out
    assert "async set cache: cache key: k; local_only: False; value: formatted-cached-value" in out
    assert "async batch set cache: cache keys: [('k2', formatted-cached-value)]; local_only: False" in out
    assert "async get cache: cache key: k; local_only: False" in out
    assert "in_memory_result: formatted-cached-value" in out
    assert out.count("get cache: cache result: formatted-cached-value") == 2


class _Clock:
    now: float = 1000.0

    def __call__(self) -> float:
        return self.now


async def _write_sync(cache: DualCache, **kwargs: object) -> None:
    cache.set_cache("key", "value", **kwargs)


async def _write_async(cache: DualCache, **kwargs: object) -> None:
    await cache.async_set_cache("key", "value", **kwargs)


async def _write_pipeline(cache: DualCache, **kwargs: object) -> None:
    await cache.async_set_cache_pipeline([("key", "value")], **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("write", [_write_sync, _write_async, _write_pipeline])
@pytest.mark.parametrize(
    ("default_redis_ttl", "write_kwargs", "redis_ttl", "in_memory_ttl"),
    [
        pytest.param(3600, {}, 3600, 60, id="redis_default_differs_from_in_memory_default"),
        pytest.param(None, {}, 60, 60, id="no_redis_default_keeps_in_memory_default"),
        pytest.param(3600, {"ttl": 99}, 99, 99, id="explicit_ttl_reaches_both_tiers"),
    ],
)
async def test_dual_cache_writes_each_tier_with_its_own_default_ttl(
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., Awaitable[None]],
    default_redis_ttl: int | None,
    write_kwargs: dict[str, int],
    redis_ttl: int,
    in_memory_ttl: int,
) -> None:
    clock: Final = _Clock()
    server: Final = FakeServer()

    class Pool(BlockingConnectionPool):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(connection_class=FakeConnection, server=server, **kwargs)

    class SyncRedis(FakeRedis):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(server=server)

    monkeypatch.setattr(time, "time", clock)
    monkeypatch.setattr(redis, "Redis", SyncRedis)
    monkeypatch.setattr(redis.asyncio, "BlockingConnectionPool", Pool)
    in_memory: Final = InMemoryCache(clock=clock)
    redis_cache: Final = RedisCache(host="dual-cache-ttl")
    cache: Final = DualCache(
        in_memory_cache=in_memory,
        redis_cache=redis_cache,
        default_in_memory_ttl=60,
        default_redis_ttl=default_redis_ttl,
    )

    try:
        await write(cache, **write_kwargs)
    finally:
        await redis_cache.disconnect()

    assert FakeRedis(server=server).ttl("key") == redis_ttl
    clock.now += in_memory_ttl - 1
    assert in_memory.get_cache("key") == "value"
    clock.now += 2
    assert in_memory.get_cache("key") is None


class _RedisWrites:
    def __init__(self) -> None:
        self.ttls: Final[dict[str, object]] = {}

    def set_cache(self, key: str, value: object, **kwargs: object) -> None:
        self.ttls[key] = kwargs.get("ttl")

    async def async_set_cache(self, key: str, value: object, **kwargs: object) -> None:
        self.ttls[key] = kwargs.get("ttl")


_OVERSIZED_REPLY: Final = {"response": "x" * (2 * 1024 * 1024)}
_SMALL_REPLY: Final = {"response": "x"}


async def _redis_ttls_after_writes(dual_cache: DualCache, redis: _RedisWrites, **kwargs: object) -> dict[str, object]:
    dual_cache.set_cache("sync_oversized", _OVERSIZED_REPLY, **kwargs)
    await dual_cache.async_set_cache("async_oversized", _OVERSIZED_REPLY, **kwargs)
    dual_cache.set_cache("sync_small", _SMALL_REPLY, **kwargs)
    await dual_cache.async_set_cache("async_small", _SMALL_REPLY, **kwargs)
    return redis.ttls


@pytest.mark.asyncio
async def test_a_reply_too_large_for_memory_stays_in_redis_as_long_as_memory_would_have_held_it():
    redis_writes: Final = _RedisWrites()
    memory: Final = InMemoryCache.for_responses()
    dual_cache: Final = DualCache(in_memory_cache=memory, redis_cache=redis_writes)  # pyright: ignore[reportArgumentType]  # records the Redis writes

    ttls: Final = await _redis_ttls_after_writes(dual_cache, redis_writes)

    assert memory.get_cache("sync_oversized") is None and memory.get_cache("async_oversized") is None
    assert ttls == {
        "sync_oversized": memory.default_ttl,
        "async_oversized": memory.default_ttl,
        "sync_small": None,
        "async_small": None,
    }


@pytest.mark.asyncio
async def test_a_configured_ttl_still_decides_how_long_redis_keeps_a_reply_too_large_for_memory():
    explicit_writes: Final = _RedisWrites()
    explicit: Final = DualCache(in_memory_cache=InMemoryCache.for_responses(), redis_cache=explicit_writes)  # pyright: ignore[reportArgumentType]  # records the Redis writes
    default_writes: Final = _RedisWrites()
    with_default: Final = DualCache(
        in_memory_cache=InMemoryCache.for_responses(),
        redis_cache=default_writes,  # pyright: ignore[reportArgumentType]  # records the Redis writes
        default_redis_ttl=45,
    )

    assert set((await _redis_ttls_after_writes(explicit, explicit_writes, ttl=30)).values()) == {30}
    assert set((await _redis_ttls_after_writes(with_default, default_writes)).values()) == {45}


@pytest.mark.asyncio
async def test_a_large_value_in_a_cache_without_the_reply_size_limit_keeps_the_redis_default_ttl():
    redis_writes: Final = _RedisWrites()
    dual_cache: Final = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis_writes)  # pyright: ignore[reportArgumentType]  # records the Redis writes

    assert set((await _redis_ttls_after_writes(dual_cache, redis_writes)).values()) == {None}


@pytest.mark.asyncio
async def test_a_small_reply_keeps_the_redis_default_ttl_when_the_in_memory_tier_stores_nothing():
    redis_writes: Final = _RedisWrites()
    memory: Final = InMemoryCache.for_responses()
    memory.max_size_in_memory = 0
    dual_cache: Final = DualCache(in_memory_cache=memory, redis_cache=redis_writes)  # pyright: ignore[reportArgumentType]  # records the Redis writes

    dual_cache.set_cache("sync_small", _SMALL_REPLY)
    await dual_cache.async_set_cache("async_small", _SMALL_REPLY)

    assert redis_writes.ttls == {"sync_small": None, "async_small": None}
