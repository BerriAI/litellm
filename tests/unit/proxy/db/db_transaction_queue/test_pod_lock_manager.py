import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


from litellm._logging import verbose_db_logger, verbose_proxy_logger
from litellm._logging_facilities import configure_logging_facilities
from litellm.caching.redis_cache import RedisCircuitBreakerOpenError
from litellm.constants import DEFAULT_CRON_JOB_LOCK_TTL_SECONDS
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager


class MockRedisCache:
    def __init__(self):
        self.async_set_cache = AsyncMock()
        self.async_get_cache = AsyncMock()
        self.async_delete_cache = AsyncMock()


@pytest.fixture
def mock_redis():
    return MockRedisCache()


@pytest.fixture
def pod_lock_manager(mock_redis):
    return PodLockManager(redis_cache=mock_redis)


@pytest.mark.asyncio
async def test_acquire_lock_success(pod_lock_manager, mock_redis):
    """
    Test that the lock is acquired successfully when no existing lock exists
    """
    # Mock successful acquisition (SET NX returns True)
    mock_redis.async_set_cache.return_value = True

    result = await pod_lock_manager.acquire_lock(
        cronjob_id="test_job",
    )
    assert result == True

    # Verify set_cache was called with correct parameters
    lock_key = pod_lock_manager.get_redis_lock_key(cronjob_id="test_job")
    mock_redis.async_set_cache.assert_called_once_with(
        lock_key,
        pod_lock_manager.pod_id,
        nx=True,
        ttl=DEFAULT_CRON_JOB_LOCK_TTL_SECONDS,
    )


@pytest.mark.asyncio
async def test_acquire_lock_existing_active(pod_lock_manager, mock_redis):
    """
    Test that the lock is not acquired if there's an active lock by different pod
    """
    # Mock failed acquisition (SET NX returns False)
    mock_redis.async_set_cache.return_value = False
    # Mock get_cache to return a different pod's ID
    mock_redis.async_get_cache.return_value = "different_pod_id"

    result = await pod_lock_manager.acquire_lock(
        cronjob_id="test_job",
    )
    assert result == False

    # Verify set_cache was called
    mock_redis.async_set_cache.assert_called_once()
    # Verify get_cache was called to check existing lock
    lock_key = pod_lock_manager.get_redis_lock_key(cronjob_id="test_job")
    mock_redis.async_get_cache.assert_called_once_with(lock_key)


@pytest.mark.asyncio
async def test_acquire_lock_expired(pod_lock_manager, mock_redis):
    """
    Test that the lock can be acquired if existing lock is expired
    """
    # Mock failed acquisition first (SET NX returns False)
    mock_redis.async_set_cache.return_value = False

    # Simulate an expired lock by having the TTL return a value
    # Since Redis auto-expires keys, an expired lock would be absent
    # So we'll simulate a retry after the first check fails

    # First check returns a value (lock exists)
    mock_redis.async_get_cache.return_value = "different_pod_id"

    # Then set succeeds on retry (simulating key expiring between checks)
    mock_redis.async_set_cache.side_effect = [False, True]

    result = await pod_lock_manager.acquire_lock(
        cronjob_id="test_job",
    )
    assert result == False  # First attempt fails

    # Reset mock for a second attempt
    mock_redis.async_set_cache.reset_mock()
    mock_redis.async_set_cache.return_value = True

    # Try again (simulating the lock expired)
    result = await pod_lock_manager.acquire_lock(
        cronjob_id="test_job",
    )
    assert result == True

    # Verify set_cache was called again
    mock_redis.async_set_cache.assert_called_once()


@pytest.mark.asyncio
async def test_release_lock_success(pod_lock_manager, mock_redis):
    """
    Test that the release lock works when the current pod holds the lock
    """
    # Mock get_cache to return this pod's ID
    mock_redis.async_get_cache.return_value = pod_lock_manager.pod_id
    # Mock successful deletion
    mock_redis.async_delete_cache.return_value = 1

    await pod_lock_manager.release_lock(
        cronjob_id="test_job",
    )

    # Verify get_cache was called
    lock_key = pod_lock_manager.get_redis_lock_key(cronjob_id="test_job")
    mock_redis.async_get_cache.assert_called_once_with(lock_key)
    # Verify delete_cache was called
    mock_redis.async_delete_cache.assert_called_once_with(lock_key)


@pytest.mark.asyncio
async def test_release_lock_different_pod(pod_lock_manager, mock_redis):
    """
    Test that the release lock doesn't delete when a different pod holds the lock
    """
    # Mock get_cache to return a different pod's ID
    mock_redis.async_get_cache.return_value = "different_pod_id"

    await pod_lock_manager.release_lock(
        cronjob_id="test_job",
    )

    # Verify get_cache was called
    lock_key = pod_lock_manager.get_redis_lock_key(cronjob_id="test_job")
    mock_redis.async_get_cache.assert_called_once_with(lock_key)
    # Verify delete_cache was NOT called
    mock_redis.async_delete_cache.assert_not_called()


@pytest.mark.asyncio
async def test_release_lock_no_lock(pod_lock_manager, mock_redis):
    """
    Test release lock behavior when no lock exists
    """
    # Mock get_cache to return None (no lock)
    mock_redis.async_get_cache.return_value = None

    await pod_lock_manager.release_lock(
        cronjob_id="test_job",
    )

    # Verify get_cache was called
    lock_key = pod_lock_manager.get_redis_lock_key(cronjob_id="test_job")
    mock_redis.async_get_cache.assert_called_once_with(lock_key)
    # Verify delete_cache was NOT called
    mock_redis.async_delete_cache.assert_not_called()


@pytest.mark.asyncio
async def test_redis_none(monkeypatch):
    """
    Test behavior when redis_cache is None
    """
    pod_lock_manager = PodLockManager(redis_cache=None)

    # Test acquire_lock with None redis_cache
    assert (
        await pod_lock_manager.acquire_lock(
            cronjob_id="test_job",
        )
        is None
    )

    # Test release_lock with None redis_cache (should not raise exception)
    await pod_lock_manager.release_lock(
        cronjob_id="test_job",
    )


@pytest.mark.asyncio
async def test_redis_error_handling(pod_lock_manager, mock_redis):
    """
    Test error handling in Redis operations
    """
    # Mock exceptions for Redis operations
    mock_redis.async_set_cache.side_effect = Exception("Redis error")
    mock_redis.async_get_cache.side_effect = Exception("Redis error")
    mock_redis.async_delete_cache.side_effect = Exception("Redis error")

    # Test acquire_lock error handling
    result = await pod_lock_manager.acquire_lock(
        cronjob_id="test_job",
    )
    assert result == False

    # Reset side effect for get_cache for the release test
    mock_redis.async_get_cache.side_effect = None
    mock_redis.async_get_cache.return_value = pod_lock_manager.pod_id

    # Test release_lock error handling (should not raise exception)
    await pod_lock_manager.release_lock(
        cronjob_id="test_job",
    )


@pytest.mark.asyncio
async def test_shared_cron_lock_lines_follow_the_proxy_level_while_the_database_level_is_quiet(
    pod_lock_manager, mock_redis, caplog
):
    mock_redis.async_set_cache.return_value = True
    original_levels: Final = tuple((logger, logger.level) for logger in (verbose_proxy_logger, verbose_db_logger))
    caplog.set_level(logging.DEBUG)
    try:
        configure_logging_facilities({"facilities": {"proxy": "INFO", "database": "ERROR"}})
        assert await pod_lock_manager.acquire_lock(cronjob_id="slack_alerting_job") is True
    finally:
        configure_logging_facilities(None)
        for logger, level in original_levels:
            logger.setLevel(level)

    assert [(r.name, r.levelname) for r in caplog.records if "successfully acquired" in r.getMessage()] == [
        ("LiteLLM Proxy", "INFO")
    ]

@pytest.mark.asyncio
async def test_lock_refused_by_the_open_circuit_breaker_is_not_logged_as_an_error(pod_lock_manager, mock_redis, caplog):
    """Every cron job retries its lock on a timer, so an open breaker must not add an error line per cycle."""
    refused = RedisCircuitBreakerOpenError("Redis circuit breaker is open - skipping async_set_cache")
    mock_redis.async_set_cache.side_effect = refused
    mock_redis.async_get_cache.return_value = pod_lock_manager.pod_id
    mock_redis.async_delete_cache.side_effect = refused

    with caplog.at_level(logging.ERROR):
        acquired = await pod_lock_manager.acquire_lock(cronjob_id="test_job")
        await pod_lock_manager.release_lock(cronjob_id="test_job")

    assert acquired is False
    assert caplog.records == []


@pytest.mark.asyncio
async def test_bytes_handling(pod_lock_manager, mock_redis):
    """
    Test handling of bytes values from Redis
    """
    # Mock failed acquisition
    mock_redis.async_set_cache.return_value = False
    # Mock get_cache to return bytes
    mock_redis.async_get_cache.return_value = pod_lock_manager.pod_id.encode("utf-8")

    result = await pod_lock_manager.acquire_lock(
        cronjob_id="test_job",
    )
    assert result == True

    # Reset for release test
    mock_redis.async_get_cache.return_value = pod_lock_manager.pod_id.encode("utf-8")
    mock_redis.async_delete_cache.return_value = 1

    await pod_lock_manager.release_lock(
        cronjob_id="test_job",
    )
    mock_redis.async_delete_cache.assert_called_once()


@pytest.mark.asyncio
async def test_concurrent_lock_acquisition_simulation():
    """
    Simulate multiple pods trying to acquire the lock simultaneously
    """
    mock_redis = MockRedisCache()
    pod1 = PodLockManager(redis_cache=mock_redis)
    pod2 = PodLockManager(redis_cache=mock_redis)
    pod3 = PodLockManager(redis_cache=mock_redis)

    # Simulate first pod getting the lock
    mock_redis.async_set_cache.return_value = True

    # First pod should get the lock
    result1 = await pod1.acquire_lock(
        cronjob_id="test_job",
    )
    assert result1 == True

    # Simulate other pods failing to get the lock
    mock_redis.async_set_cache.return_value = False
    mock_redis.async_get_cache.return_value = pod1.pod_id

    # Other pods should fail to acquire
    result2 = await pod2.acquire_lock(
        cronjob_id="test_job",
    )
    result3 = await pod3.acquire_lock(
        cronjob_id="test_job",
    )

    # Since other pods don't have the lock, they should get False
    assert result2 == False
    assert result3 == False


@pytest.mark.asyncio
async def test_lock_takeover_race_condition(mock_redis):
    """
    Test scenario where multiple pods try to take over an expired lock using Redis
    """
    pod1 = PodLockManager(redis_cache=mock_redis)
    pod2 = PodLockManager(redis_cache=mock_redis)

    # Simulate first pod's acquisition succeeding
    mock_redis.async_set_cache.return_value = True

    # First pod should successfully acquire
    result1 = await pod1.acquire_lock(
        cronjob_id="test_job",
    )
    assert result1 == True

    # Simulate race condition: second pod tries but fails
    mock_redis.async_set_cache.return_value = False
    mock_redis.async_get_cache.return_value = pod1.pod_id

    # Second pod should fail to acquire
    result2 = await pod2.acquire_lock(
        cronjob_id="test_job",
    )
    assert result2 == False


@pytest.mark.asyncio
async def test_release_lock_uses_atomic_compare_delete_script_when_available(pod_lock_manager, mock_redis):
    """
    Test that release_lock prefers atomic compare-and-delete Lua script when
    redis cache exposes script registration.
    """
    script_callable = AsyncMock(return_value=1)
    mock_redis.async_register_script = MagicMock(return_value=script_callable)

    await pod_lock_manager.release_lock(cronjob_id="test_job")

    lock_key = pod_lock_manager.get_redis_lock_key(cronjob_id="test_job")
    mock_redis.async_register_script.assert_called_once_with(PodLockManager._COMPARE_AND_DELETE_LOCK_SCRIPT)
    script_callable.assert_called_once_with(keys=[lock_key], args=[json.dumps(pod_lock_manager.pod_id)])
    mock_redis.async_get_cache.assert_not_called()
    mock_redis.async_delete_cache.assert_not_called()


@pytest.mark.asyncio
async def test_release_lock_reuses_registered_script(pod_lock_manager, mock_redis):
    """
    Test script registration is cached on manager instance and reused.
    """
    script_callable = AsyncMock(return_value=0)
    mock_redis.async_register_script = MagicMock(return_value=script_callable)

    await pod_lock_manager.release_lock(cronjob_id="test_job")
    await pod_lock_manager.release_lock(cronjob_id="test_job")

    assert mock_redis.async_register_script.call_count == 1


@pytest.mark.asyncio
async def test_release_lock_lua_path_emits_released_event(pod_lock_manager, mock_redis):
    """
    Test that _emit_released_lock_event is called when the Lua path returns 1
    (successful release).
    """
    script_callable = AsyncMock(return_value=1)
    mock_redis.async_register_script = MagicMock(return_value=script_callable)

    with patch.object(pod_lock_manager, "_emit_released_lock_event") as mock_emit:
        await pod_lock_manager.release_lock(cronjob_id="test_job")

    mock_emit.assert_called_once_with(cronjob_id="test_job", pod_id=pod_lock_manager.pod_id)


class FakeRedisLockStore:
    """
    Minimal stand-in that mirrors how RedisCache actually stores values:
    async_set_cache JSON-encodes the value, and the compare-and-delete Lua
    script compares against the raw stored bytes. This is what exposes the
    quoted-vs-raw mismatch that a value-agnostic mock cannot catch.
    """

    def __init__(self):
        self.store: dict = {}

    async def async_set_cache(self, key, value, nx=False, ttl=None, **kwargs):
        if nx and key in self.store:
            return None
        self.store[key] = json.dumps(value)
        return True

    async def async_get_cache(self, key, **kwargs):
        raw = self.store.get(key)
        return json.loads(raw) if raw is not None else None

    async def async_delete_cache(self, key, **kwargs):
        return 1 if self.store.pop(key, None) is not None else 0

    def async_register_script(self, script):
        async def _run(keys, args):
            key = keys[0]
            if self.store.get(key) == args[0]:
                del self.store[key]
                return 1
            return 0

        return _run


@pytest.mark.asyncio
async def test_release_lock_deletes_lock_held_by_same_pod():
    """
    Regression: acquire_lock stores the pod_id JSON-encoded, so release_lock's
    Lua compare-and-delete must use the same encoding or the comparison never
    matches and the lock leaks until its TTL expires (stalling the spend-update
    drain and growing the Redis transaction buffers).
    """
    redis = FakeRedisLockStore()
    pod = PodLockManager(redis_cache=redis)
    lock_key = PodLockManager.get_redis_lock_key("db_spend_update_job")

    acquired = await pod.acquire_lock(cronjob_id="db_spend_update_job")
    assert acquired is True
    assert lock_key in redis.store

    await pod.release_lock(cronjob_id="db_spend_update_job")
    assert lock_key not in redis.store


@pytest.mark.asyncio
async def test_release_lock_preserves_lock_held_by_other_pod():
    """
    A pod must not release a lock currently held by a different pod, even with
    the encoding fix in place.
    """
    redis = FakeRedisLockStore()
    holder = PodLockManager(redis_cache=redis)
    other = PodLockManager(redis_cache=redis)
    lock_key = PodLockManager.get_redis_lock_key("db_spend_update_job")

    assert await holder.acquire_lock(cronjob_id="db_spend_update_job") is True

    await other.release_lock(cronjob_id="db_spend_update_job")
    assert redis.store.get(lock_key) == json.dumps(holder.pod_id)


class LockExpiringOnReadStore(FakeRedisLockStore):
    """
    A Redis whose scripts fail when registered while `scripting_allowed` is False, and whose
    lock expires and is taken by `successor` right after the releasing pod reads it.
    """

    def __init__(self, successor: str) -> None:
        super().__init__()
        self.successor: Final = successor
        self.scripting_allowed = False

    async def async_get_cache(self, key, **kwargs):
        owner: Final = await super().async_get_cache(key, **kwargs)
        self.store[key] = json.dumps(self.successor)
        return owner

    def async_register_script(self, script):
        if self.scripting_allowed:
            return super().async_register_script(script)

        async def _refuse(keys, args):
            raise RuntimeError("NOPERM this user has no permissions to run the 'evalsha' command")

        return _refuse


@pytest.mark.asyncio
async def test_release_lock_never_frees_a_successors_lock_when_lua_execution_fails():
    """
    Regression: a failed Lua release fell back to GET then DEL, so a lock that expired and
    was taken by another pod between the two calls was deleted under its new owner.
    """
    redis: Final = LockExpiringOnReadStore(successor="pod-b")
    pod: Final = PodLockManager(redis_cache=redis)
    lock_key: Final = PodLockManager.get_redis_lock_key("db_spend_update_job")

    assert await pod.acquire_lock(cronjob_id="db_spend_update_job") is True
    await pod.release_lock(cronjob_id="db_spend_update_job")
    assert lock_key in redis.store


@pytest.mark.asyncio
async def test_release_lock_succeeds_once_lua_execution_recovers():
    """One failed Lua release must not stop the same pod from releasing the lock later."""
    redis: Final = LockExpiringOnReadStore(successor="pod-b")
    pod: Final = PodLockManager(redis_cache=redis)
    lock_key: Final = PodLockManager.get_redis_lock_key("db_spend_update_job")

    assert await pod.acquire_lock(cronjob_id="db_spend_update_job") is True
    await pod.release_lock(cronjob_id="db_spend_update_job")
    redis.scripting_allowed = True
    await pod.release_lock(cronjob_id="db_spend_update_job")
    assert lock_key not in redis.store


@pytest.mark.asyncio
async def test_acquire_lock_own_lock_not_reentrant(pod_lock_manager, mock_redis):
    """With allow_reentrant=False a live lock means the window's work is done, so even
    the holder gets False; the default stays reentrant for leader-election callers."""
    mock_redis.async_set_cache.return_value = False
    mock_redis.async_get_cache.return_value = pod_lock_manager.pod_id

    assert await pod_lock_manager.acquire_lock(cronjob_id="test_job", allow_reentrant=False) is False
    assert await pod_lock_manager.acquire_lock(cronjob_id="test_job") is True


@pytest.mark.asyncio
async def test_extend_lock_refuses_non_atomic_renewal_without_lua(
    pod_lock_manager: PodLockManager, mock_redis: MockRedisCache
) -> None:
    assert await pod_lock_manager.extend_lock(cronjob_id="test_job", ttl=60) is False
    mock_redis.async_set_cache.assert_not_called()

    failing_script: Final = AsyncMock(side_effect=RuntimeError("NOSCRIPT"))
    mock_redis.async_register_script = MagicMock(return_value=failing_script)
    assert await pod_lock_manager.extend_lock(cronjob_id="test_job", ttl=60) is False
    mock_redis.async_set_cache.assert_not_called()
    assert pod_lock_manager._extend_lock_script is None


@pytest.mark.asyncio
async def test_extend_lock_uses_atomic_lua_compare_and_expire(
    pod_lock_manager: PodLockManager, mock_redis: MockRedisCache
) -> None:
    script_callable: Final = AsyncMock(return_value=1)
    mock_redis.async_register_script = MagicMock(return_value=script_callable)

    assert await pod_lock_manager.extend_lock(cronjob_id="test_job", ttl=90) is True

    lock_key: Final = pod_lock_manager.get_redis_lock_key(cronjob_id="test_job")
    script_callable.assert_called_once_with(
        keys=[lock_key],
        args=[json.dumps(pod_lock_manager.pod_id), "90"],
    )
