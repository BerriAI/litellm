import json
import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.caching.redis_cache import RedisCache, RedisCircuitBreakerOpenError
from litellm.proxy.health_check_utils.shared_health_check_manager import (
    SharedHealthCheckManager,
)


class _MockFallbackRedisCache:
    """Minimal cache mock without Lua script registration."""

    def __init__(self) -> None:
        self.async_set_cache = AsyncMock()
        self.async_get_cache = AsyncMock()
        self.async_delete_cache = AsyncMock()


class _FakeRedisLockStore:
    """Stand-in mirroring RedisCache JSON-encoded storage and atomic Lua compare-and-delete."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def async_set_cache(self, key: str, value: object, nx: bool = False, ttl: int | None = None, **kwargs):
        if nx and key in self.store:
            return None
        self.store[key] = json.dumps(value)
        return True

    async def async_get_cache(self, key: str, **kwargs):
        raw = self.store.get(key)
        return json.loads(raw) if raw is not None else None

    async def async_delete_cache(self, key: str, **kwargs):
        return 1 if self.store.pop(key, None) is not None else 0

    def async_register_script(self, script: str):
        async def _run(keys, args):
            key = keys[0]
            if self.store.get(key) == args[0]:
                del self.store[key]
                return 1
            return 0

        return _run


class _FakeAsyncRedisClient:
    """In-memory stand-in for redis.asyncio.Redis supporting SET NX, GET, DEL, and register_script."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.delete_calls: int = 0
        self.script_calls: int = 0

    async def set(self, name: str, value: str, nx: bool = False, ex: int | None = None):
        if nx and name in self.store:
            return None
        self.store[name] = value
        return True

    async def get(self, name: str):
        raw = self.store.get(name)
        return raw.encode("utf-8") if raw is not None else None

    async def delete(self, name: str):
        self.delete_calls += 1
        return 1 if self.store.pop(name, None) is not None else 0

    def register_script(self, script: str):
        async def _execute(keys, args, client=None):
            self.script_calls += 1
            key = keys[0]
            if self.store.get(key) == args[0]:
                del self.store[key]
                return 1
            return 0

        return _execute


class TestSharedHealthCheckManager:
    """Test cases for SharedHealthCheckManager"""

    @pytest.fixture
    def mock_redis_cache(self):
        """Mock Redis cache for testing"""
        return _MockFallbackRedisCache()

    @pytest.fixture
    def shared_health_manager(self, mock_redis_cache):
        """Create SharedHealthCheckManager instance for testing"""
        return SharedHealthCheckManager(
            redis_cache=mock_redis_cache,
            health_check_ttl=300,
            lock_ttl=60,
        )

    def test_initialization(self, mock_redis_cache):
        """Test SharedHealthCheckManager initialization"""
        manager = SharedHealthCheckManager(
            redis_cache=mock_redis_cache,
            health_check_ttl=300,
            lock_ttl=60,
        )

        assert manager.redis_cache == mock_redis_cache
        assert manager.health_check_ttl == 300
        assert manager.lock_ttl == 60
        assert manager.pod_id.startswith("pod_")

    def test_initialization_without_redis(self):
        """Test SharedHealthCheckManager initialization without Redis"""
        manager = SharedHealthCheckManager(redis_cache=None)

        assert manager.redis_cache is None
        assert manager.health_check_ttl == 300  # Default value
        assert manager.lock_ttl == 60  # Default value

    def test_get_health_check_lock_key(self):
        """Test getting health check lock key"""
        key = SharedHealthCheckManager.get_health_check_lock_key()
        assert key == "health_check_lock"

    def test_get_health_check_cache_key(self):
        """Test getting health check cache key"""
        key = SharedHealthCheckManager.get_health_check_cache_key()
        assert key == "health_check_results"

    @pytest.mark.asyncio
    async def test_acquire_health_check_lock_success(self, shared_health_manager, mock_redis_cache):
        """Test successful lock acquisition"""
        mock_redis_cache.async_set_cache.return_value = True

        result = await shared_health_manager.acquire_health_check_lock()

        assert result is True
        mock_redis_cache.async_set_cache.assert_called_once_with(
            "health_check_lock",
            shared_health_manager.pod_id,
            nx=True,
            ttl=60,
        )

    @pytest.mark.asyncio
    async def test_acquire_health_check_lock_failure(self, shared_health_manager, mock_redis_cache):
        """Test failed lock acquisition"""
        mock_redis_cache.async_set_cache.return_value = False

        result = await shared_health_manager.acquire_health_check_lock()

        assert result is False

    @pytest.mark.asyncio
    async def test_acquire_health_check_lock_no_redis(self):
        """Test lock acquisition without Redis"""
        manager = SharedHealthCheckManager(redis_cache=None)

        result = await manager.acquire_health_check_lock()

        assert result is False

    @pytest.mark.asyncio
    async def test_acquire_health_check_lock_exception(self, shared_health_manager, mock_redis_cache):
        """Test lock acquisition with exception"""
        mock_redis_cache.async_set_cache.side_effect = Exception("Redis error")

        result = await shared_health_manager.acquire_health_check_lock()

        assert result is False

    @pytest.mark.asyncio
    async def test_release_health_check_lock_success(self, shared_health_manager, mock_redis_cache):
        """Test successful lock release"""
        mock_redis_cache.async_get_cache.return_value = shared_health_manager.pod_id

        await shared_health_manager.release_health_check_lock()

        mock_redis_cache.async_get_cache.assert_called_once_with("health_check_lock")
        mock_redis_cache.async_delete_cache.assert_called_once_with("health_check_lock")

    @pytest.mark.asyncio
    async def test_release_health_check_lock_wrong_owner(self, shared_health_manager, mock_redis_cache):
        """Test lock release when not the owner"""
        mock_redis_cache.async_get_cache.return_value = "other_pod_id"

        await shared_health_manager.release_health_check_lock()

        mock_redis_cache.async_get_cache.assert_called_once_with("health_check_lock")
        mock_redis_cache.async_delete_cache.assert_not_called()

    @pytest.mark.asyncio
    async def test_release_health_check_lock_no_redis(self):
        """Test lock release without Redis"""
        manager = SharedHealthCheckManager(redis_cache=None)

        # Should not raise exception
        await manager.release_health_check_lock()

    @pytest.mark.asyncio
    async def test_get_cached_health_check_results_success(self, shared_health_manager, mock_redis_cache):
        """Test getting cached health check results successfully"""
        current_time = time.time()
        cached_data = {
            "healthy_endpoints": [{"model": "test-model"}],
            "unhealthy_endpoints": [],
            "healthy_count": 1,
            "unhealthy_count": 0,
            "timestamp": current_time - 100,  # 100 seconds ago
            "checked_by": "test_pod",
        }
        mock_redis_cache.async_get_cache.return_value = json.dumps(cached_data)

        result = await shared_health_manager.get_cached_health_check_results()

        assert result is not None
        assert result["healthy_count"] == 1
        assert result["unhealthy_count"] == 0

    @pytest.mark.asyncio
    async def test_get_cached_health_check_results_expired(self, shared_health_manager, mock_redis_cache):
        """Test getting expired cached health check results"""
        current_time = time.time()
        cached_data = {
            "healthy_endpoints": [{"model": "test-model"}],
            "unhealthy_endpoints": [],
            "healthy_count": 1,
            "unhealthy_count": 0,
            "timestamp": current_time - 400,  # 400 seconds ago (expired)
            "checked_by": "test_pod",
        }
        mock_redis_cache.async_get_cache.return_value = json.dumps(cached_data)

        result = await shared_health_manager.get_cached_health_check_results()

        assert result is None

    @pytest.mark.asyncio
    async def test_get_cached_health_check_results_no_cache(self, shared_health_manager, mock_redis_cache):
        """Test getting cached results when no cache exists"""
        mock_redis_cache.async_get_cache.return_value = None

        result = await shared_health_manager.get_cached_health_check_results()

        assert result is None

    @pytest.mark.asyncio
    async def test_get_cached_health_check_results_no_redis(self):
        """Test getting cached results without Redis"""
        manager = SharedHealthCheckManager(redis_cache=None)

        result = await manager.get_cached_health_check_results()

        assert result is None

    @pytest.mark.asyncio
    async def test_cache_health_check_results_success(self, shared_health_manager, mock_redis_cache):
        """Test caching health check results successfully"""
        healthy_endpoints = [{"model": "test-model-1"}]
        unhealthy_endpoints = [{"model": "test-model-2"}]

        await shared_health_manager.cache_health_check_results(healthy_endpoints, unhealthy_endpoints)

        mock_redis_cache.async_set_cache.assert_called_once()
        call_args = mock_redis_cache.async_set_cache.call_args
        assert call_args[0][0] == "health_check_results"  # key
        assert call_args[1]["ttl"] == 300  # ttl

        # Verify cached data structure
        cached_data = json.loads(call_args[0][1])
        assert cached_data["healthy_endpoints"] == healthy_endpoints
        assert cached_data["unhealthy_endpoints"] == unhealthy_endpoints
        assert cached_data["healthy_count"] == 1
        assert cached_data["unhealthy_count"] == 1
        assert "timestamp" in cached_data
        assert cached_data["checked_by"] == shared_health_manager.pod_id

    @pytest.mark.asyncio
    async def test_cache_health_check_results_no_redis(self):
        """Test caching results without Redis"""
        manager = SharedHealthCheckManager(redis_cache=None)

        # Should not raise exception
        await manager.cache_health_check_results([], [])

    @pytest.mark.asyncio
    async def test_perform_shared_health_check_with_cache(self, shared_health_manager, mock_redis_cache):
        """Test performing shared health check when cache is available"""
        # Mock cached results
        cached_data = {
            "healthy_endpoints": [{"model": "cached-model"}],
            "unhealthy_endpoints": [],
            "healthy_count": 1,
            "unhealthy_count": 0,
            "timestamp": time.time() - 100,
        }
        mock_redis_cache.async_get_cache.return_value = json.dumps(cached_data)

        model_list = [{"model_name": "test-model", "litellm_params": {"model": "test-model"}}]

        with patch("litellm.proxy.health_check_utils.shared_health_check_manager.perform_health_check") as mock_perform:
            healthy, unhealthy, _ = await shared_health_manager.perform_shared_health_check(model_list, details=True)

        # Should return cached results, not call perform_health_check
        assert healthy == [{"model": "cached-model"}]
        assert unhealthy == []
        mock_perform.assert_not_called()

    @pytest.mark.asyncio
    async def test_perform_shared_health_check_with_lock_acquisition(self, shared_health_manager, mock_redis_cache):
        """Test performing shared health check when acquiring lock"""
        # No cached results
        mock_redis_cache.async_get_cache.return_value = None
        # Lock acquisition succeeds
        mock_redis_cache.async_set_cache.return_value = True

        model_list = [{"model_name": "test-model", "litellm_params": {"model": "test-model"}}]
        expected_healthy = [{"model": "test-model", "status": "healthy"}]
        expected_unhealthy = []

        with patch("litellm.proxy.health_check_utils.shared_health_check_manager.perform_health_check") as mock_perform:
            mock_perform.return_value = (expected_healthy, expected_unhealthy, {})

            healthy, unhealthy, _ = await shared_health_manager.perform_shared_health_check(model_list, details=True)

        # Should call perform_health_check and cache results
        mock_perform.assert_called_once_with(
            model_list=model_list,
            details=True,
            max_concurrency=None,
            health_check_skip_disabled_background_models=False,
            router=None,
        )
        assert healthy == expected_healthy
        assert unhealthy == expected_unhealthy

        # Should cache the results
        assert mock_redis_cache.async_set_cache.call_count >= 2  # Lock + cache

    @pytest.mark.asyncio
    async def test_perform_shared_health_check_lock_failed_then_cache(self, shared_health_manager, mock_redis_cache):
        """Test performing shared health check when lock fails but cache becomes available during polling"""
        # First call: no cache, lock fails
        # Polling finds cache on first iteration
        mock_redis_cache.async_get_cache.side_effect = [
            None,  # No cache initially (get_cached_health_check_results)
            json.dumps(
                {  # Cache available on first poll iteration
                    "healthy_endpoints": [{"model": "cached-model"}],
                    "unhealthy_endpoints": [],
                    "healthy_count": 1,
                    "unhealthy_count": 0,
                    "timestamp": time.time() - 100,
                }
            ),
        ]
        mock_redis_cache.async_set_cache.return_value = False  # Lock acquisition fails

        model_list = [{"model_name": "test-model", "litellm_params": {"model": "test-model"}}]

        with patch("asyncio.sleep") as mock_sleep:  # Mock sleep to avoid actual delay
            healthy, unhealthy, _ = await shared_health_manager.perform_shared_health_check(model_list, details=True)

        # Should poll once (5s interval) and find cached results
        mock_sleep.assert_called_once_with(5)
        assert healthy == [{"model": "cached-model"}]
        assert unhealthy == []

    @pytest.mark.asyncio
    async def test_perform_shared_health_check_fallback(self, mock_redis_cache):
        """Test performing shared health check with fallback to local health check"""
        # Use short lock_ttl so the polling loop only runs 2 iterations
        manager = SharedHealthCheckManager(
            redis_cache=mock_redis_cache,
            health_check_ttl=300,
            lock_ttl=10,
        )

        # No cache ever, lock always held by another pod
        mock_redis_cache.async_get_cache.side_effect = [
            None,  # Initial cache check
            None,  # Iteration 1: cache check
            "other_pod",  # Iteration 1: lock check (still held)
            None,  # Iteration 2: cache check
            "other_pod",  # Iteration 2: lock check (still held)
        ]
        mock_redis_cache.async_set_cache.return_value = False  # Lock acquisition fails

        model_list = [{"model_name": "test-model", "litellm_params": {"model": "test-model"}}]
        expected_healthy = [{"model": "test-model", "status": "healthy"}]
        expected_unhealthy = []

        with (
            patch("asyncio.sleep") as mock_sleep,
            patch("litellm.proxy.health_check_utils.shared_health_check_manager.perform_health_check") as mock_perform,
        ):
            mock_perform.return_value = (expected_healthy, expected_unhealthy, {})

            healthy, unhealthy, _ = await manager.perform_shared_health_check(model_list, details=True)

        # Should poll twice (5s * 2 = 10s >= lock_ttl) then fall back
        assert mock_sleep.call_count == 2
        mock_sleep.assert_called_with(5)
        mock_perform.assert_called_once_with(
            model_list=model_list,
            details=True,
            max_concurrency=None,
            health_check_skip_disabled_background_models=False,
            router=None,
        )
        assert healthy == expected_healthy
        assert unhealthy == expected_unhealthy

    @pytest.mark.asyncio
    async def test_perform_shared_health_check_early_exit_orphaned_lock(self, shared_health_manager, mock_redis_cache):
        """Test that polling exits early when the lock disappears without a cache write (crash recovery)"""
        mock_redis_cache.async_get_cache.side_effect = [
            None,  # Initial cache check
            None,  # Iteration 1: cache check (still no cache)
            None,  # Iteration 1: lock check -> lock gone (holder crashed)
        ]
        mock_redis_cache.async_set_cache.return_value = False  # Lock acquisition fails

        model_list = [{"model_name": "test-model", "litellm_params": {"model": "test-model"}}]
        expected_healthy = [{"model": "test-model", "status": "healthy"}]
        expected_unhealthy = []

        with (
            patch("asyncio.sleep") as mock_sleep,
            patch("litellm.proxy.health_check_utils.shared_health_check_manager.perform_health_check") as mock_perform,
        ):
            mock_perform.return_value = (expected_healthy, expected_unhealthy, {})

            healthy, unhealthy, _ = await shared_health_manager.perform_shared_health_check(model_list, details=True)

        # Should detect orphaned lock after 1 iteration and fall back immediately
        mock_sleep.assert_called_once_with(5)
        mock_perform.assert_called_once_with(
            model_list=model_list,
            details=True,
            max_concurrency=None,
            health_check_skip_disabled_background_models=False,
            router=None,
        )
        assert healthy == expected_healthy
        assert unhealthy == expected_unhealthy

    @pytest.mark.asyncio
    async def test_perform_shared_health_check_redis_error_during_polling(
        self, shared_health_manager, mock_redis_cache
    ):
        """Test that a transient Redis error during lock polling doesn't crash the loop"""
        cached_data = json.dumps(
            {
                "healthy_endpoints": [{"model": "cached-model"}],
                "unhealthy_endpoints": [],
                "healthy_count": 1,
                "unhealthy_count": 0,
                "timestamp": time.time() - 100,
            }
        )
        mock_redis_cache.async_get_cache.side_effect = [
            None,  # Initial cache check
            None,  # Iteration 1: cache check
            Exception("Redis connection lost"),  # Iteration 1: lock check errors
            cached_data,  # Iteration 2: cache check -> found!
        ]
        mock_redis_cache.async_set_cache.return_value = False  # Lock acquisition fails

        model_list = [{"model_name": "test-model", "litellm_params": {"model": "test-model"}}]

        with patch("asyncio.sleep") as mock_sleep:
            healthy, unhealthy, _ = await shared_health_manager.perform_shared_health_check(model_list, details=True)

        # Should survive the Redis error and find cache on iteration 2
        assert mock_sleep.call_count == 2
        assert healthy == [{"model": "cached-model"}]
        assert unhealthy == []

    @pytest.mark.asyncio
    async def test_perform_shared_health_check_no_redis_skips_polling(self):
        """Test that polling is skipped entirely when redis_cache is None"""
        manager = SharedHealthCheckManager(redis_cache=None)

        model_list = [{"model_name": "test-model", "litellm_params": {"model": "test-model"}}]
        expected_healthy = [{"model": "test-model", "status": "healthy"}]
        expected_unhealthy = []

        with (
            patch("asyncio.sleep") as mock_sleep,
            patch("litellm.proxy.health_check_utils.shared_health_check_manager.perform_health_check") as mock_perform,
        ):
            mock_perform.return_value = (expected_healthy, expected_unhealthy, {})

            healthy, unhealthy, _ = await manager.perform_shared_health_check(model_list, details=True)

        # Should NOT sleep at all — falls back to local health check immediately
        mock_sleep.assert_not_called()
        mock_perform.assert_called_once_with(
            model_list=model_list,
            details=True,
            max_concurrency=None,
            health_check_skip_disabled_background_models=False,
            router=None,
        )
        assert healthy == expected_healthy
        assert unhealthy == expected_unhealthy

    @pytest.mark.asyncio
    async def test_is_health_check_in_progress_true(self, shared_health_manager, mock_redis_cache):
        """Test checking if health check is in progress when it is"""
        mock_redis_cache.async_get_cache.return_value = "other_pod_id"

        result = await shared_health_manager.is_health_check_in_progress()

        assert result is True

    @pytest.mark.asyncio
    async def test_is_health_check_in_progress_false(self, shared_health_manager, mock_redis_cache):
        """Test checking if health check is in progress when it's not"""
        mock_redis_cache.async_get_cache.return_value = None

        result = await shared_health_manager.is_health_check_in_progress()

        assert result is False

    @pytest.mark.asyncio
    async def test_is_health_check_in_progress_own_lock(self, shared_health_manager, mock_redis_cache):
        """Test checking if health check is in progress when we own the lock"""
        mock_redis_cache.async_get_cache.return_value = shared_health_manager.pod_id

        result = await shared_health_manager.is_health_check_in_progress()

        assert result is False

    @pytest.mark.asyncio
    async def test_get_health_check_status(self, shared_health_manager, mock_redis_cache):
        """Test getting health check status"""
        current_time = time.time()
        cached_data = {
            "healthy_endpoints": [{"model": "test-model"}],
            "unhealthy_endpoints": [],
            "healthy_count": 1,
            "unhealthy_count": 0,
            "timestamp": current_time - 100,
            "checked_by": "test_pod",
        }

        mock_redis_cache.async_get_cache.side_effect = [
            "other_pod_id",  # Lock owner
            json.dumps(cached_data),  # Cached results
        ]

        status = await shared_health_manager.get_health_check_status()

        assert status["pod_id"] == shared_health_manager.pod_id
        assert status["redis_available"] is True
        assert status["lock_ttl"] == 60
        assert status["cache_ttl"] == 300
        assert status["lock_owner"] == "other_pod_id"
        assert status["lock_in_progress"] is True
        assert status["cache_available"] is True
        assert status["last_checked_by"] == "test_pod"
        assert "cache_age_seconds" in status

    @pytest.mark.asyncio
    async def test_get_health_check_status_no_redis(self):
        """Test getting health check status without Redis"""
        manager = SharedHealthCheckManager(redis_cache=None)

        status = await manager.get_health_check_status()

        assert status["pod_id"] == manager.pod_id
        assert status["redis_available"] is False
        assert status["lock_ttl"] == 60
        assert status["cache_ttl"] == 300

    @pytest.mark.asyncio
    async def test_release_health_check_lock_uses_atomic_lua_script(
        self, shared_health_manager, mock_redis_cache, caplog
    ):
        """When the cache exposes async_register_script, release uses atomic Lua compare-and-delete."""
        script_callable = AsyncMock(return_value=1)
        mock_redis_cache.async_register_script = MagicMock(return_value=script_callable)

        with caplog.at_level(logging.INFO):
            await shared_health_manager.release_health_check_lock()

        mock_redis_cache.async_register_script.assert_called_once_with(
            SharedHealthCheckManager._COMPARE_AND_DELETE_LOCK_SCRIPT
        )
        script_callable.assert_awaited_once_with(
            keys=["health_check_lock"],
            args=[json.dumps(shared_health_manager.pod_id)],
        )
        mock_redis_cache.async_get_cache.assert_not_called()
        mock_redis_cache.async_delete_cache.assert_not_called()
        assert any("released health check lock" in record.getMessage() for record in caplog.records)

    @pytest.mark.asyncio
    async def test_release_health_check_lock_atomic_not_owner_does_not_log_released(
        self, shared_health_manager, mock_redis_cache, caplog
    ):
        """When the Lua script returns 0, the lock was not owned by this pod and no info release is logged."""
        script_callable = AsyncMock(return_value=0)
        mock_redis_cache.async_register_script = MagicMock(return_value=script_callable)

        with caplog.at_level(logging.INFO):
            await shared_health_manager.release_health_check_lock()

        script_callable.assert_awaited_once_with(
            keys=["health_check_lock"],
            args=[json.dumps(shared_health_manager.pod_id)],
        )
        mock_redis_cache.async_get_cache.assert_not_called()
        mock_redis_cache.async_delete_cache.assert_not_called()
        assert not any("released health check lock" in record.getMessage() for record in caplog.records)

    @pytest.mark.asyncio
    async def test_release_health_check_lock_caches_script_and_refuses_non_atomic_fallback_on_error(
        self, shared_health_manager, mock_redis_cache
    ):
        """Script handle is cached across calls; on Lua failure it resets and refuses unsafe GET+DEL fallback."""
        failing_script = AsyncMock(side_effect=[1, RuntimeError("NOSCRIPT")])
        recovered_script = AsyncMock(return_value=1)
        mock_redis_cache.async_register_script = MagicMock(side_effect=[failing_script, recovered_script])

        # First call registers and caches the script
        await shared_health_manager.release_health_check_lock()
        assert mock_redis_cache.async_register_script.call_count == 1
        assert shared_health_manager._release_lock_script is failing_script

        # Second call reuses cached script, encounters error, resets handle, and does NOT call GET+DEL
        await shared_health_manager.release_health_check_lock()
        assert mock_redis_cache.async_register_script.call_count == 1
        assert shared_health_manager._release_lock_script is None
        mock_redis_cache.async_get_cache.assert_not_called()
        mock_redis_cache.async_delete_cache.assert_not_called()

        # Third call re-registers the script cleanly after reset
        await shared_health_manager.release_health_check_lock()
        assert mock_redis_cache.async_register_script.call_count == 2
        recovered_script.assert_awaited_once_with(
            keys=["health_check_lock"],
            args=[json.dumps(shared_health_manager.pod_id)],
        )

    @pytest.mark.asyncio
    async def test_release_health_check_lock_circuit_breaker_error_not_logged_at_error(
        self, shared_health_manager, mock_redis_cache, caplog
    ):
        """An open Redis circuit breaker during Lua release must not emit ERROR logs or fall back to GET+DEL."""
        script_callable = AsyncMock(
            side_effect=RedisCircuitBreakerOpenError("Redis circuit breaker is open - skipping run_script")
        )
        mock_redis_cache.async_register_script = MagicMock(return_value=script_callable)

        with caplog.at_level(logging.ERROR):
            await shared_health_manager.release_health_check_lock()

        assert caplog.records == []
        mock_redis_cache.async_get_cache.assert_not_called()
        mock_redis_cache.async_delete_cache.assert_not_called()
        assert shared_health_manager._release_lock_script is None

    @pytest.mark.asyncio
    async def test_release_health_check_lock_fallback_decodes_bytes_owner(
        self, shared_health_manager, mock_redis_cache
    ):
        """Caches without async_register_script decode bytes owners before comparing."""
        mock_redis_cache.async_get_cache.return_value = shared_health_manager.pod_id.encode("utf-8")
        mock_redis_cache.async_delete_cache.return_value = 1

        await shared_health_manager.release_health_check_lock()

        mock_redis_cache.async_get_cache.assert_called_once_with("health_check_lock")
        mock_redis_cache.async_delete_cache.assert_called_once_with("health_check_lock")

    @pytest.mark.asyncio
    async def test_release_health_check_lock_ignores_async_mock_register_script(self):
        """A coroutine-function async_register_script (e.g. bare AsyncMock) is ignored in favor of fallback."""
        bare_mock = AsyncMock()
        manager = SharedHealthCheckManager(redis_cache=bare_mock)
        bare_mock.async_get_cache.return_value = manager.pod_id
        bare_mock.async_delete_cache.return_value = 1

        await manager.release_health_check_lock()

        bare_mock.async_register_script.assert_not_called()
        bare_mock.async_get_cache.assert_called_once_with("health_check_lock")
        bare_mock.async_delete_cache.assert_called_once_with("health_check_lock")

    @pytest.mark.asyncio
    async def test_stale_release_after_lock_expiry_preserves_reacquired_lock(self):
        """End-to-end store simulation: stale release by expired holder must not delete successor's lock."""
        store = _FakeRedisLockStore()
        pod1 = SharedHealthCheckManager(redis_cache=store, lock_ttl=1)
        pod2 = SharedHealthCheckManager(redis_cache=store, lock_ttl=60)
        pod1.pod_id = "pod_1"
        pod2.pod_id = "pod_2"
        lock_key = SharedHealthCheckManager.get_health_check_lock_key()

        assert await pod1.acquire_health_check_lock() is True
        assert store.store[lock_key] == json.dumps("pod_1")

        # Simulate lock TTL expiry and second pod acquiring the lock
        del store.store[lock_key]
        assert await pod2.acquire_health_check_lock() is True
        assert store.store[lock_key] == json.dumps("pod_2")

        # Pod 1's delayed release must NOT delete pod 2's lock
        await pod1.release_health_check_lock()
        assert store.store.get(lock_key) == json.dumps("pod_2")

        # Pod 2 releases its own lock cleanly
        await pod2.release_health_check_lock()
        assert lock_key not in store.store

    @pytest.mark.asyncio
    async def test_release_health_check_lock_has_no_toctou_window_between_get_and_del(self, monkeypatch):
        """Reproduces issue #43484: interleaving expiry+reacquire between GET and DEL cannot occur with atomic Lua."""
        store = _FakeRedisLockStore()
        pod1 = SharedHealthCheckManager(redis_cache=store, lock_ttl=1)
        pod2 = SharedHealthCheckManager(redis_cache=store, lock_ttl=60)
        pod1.pod_id = "pod_1"
        pod2.pod_id = "pod_2"
        lock_key = SharedHealthCheckManager.get_health_check_lock_key()

        assert await pod1.acquire_health_check_lock() is True

        # Wrap store so that if release_health_check_lock still did a non-atomic GET+DEL,
        # the lock would expire and be reacquired by pod 2 right after GET, causing DEL
        # to delete pod 2's active lock.
        original_get = store.async_get_cache
        toctou_triggered = False

        async def get_with_interleaved_takeover(key: str, **kwargs):
            nonlocal toctou_triggered
            owner = await original_get(key, **kwargs)
            toctou_triggered = True
            del store.store[lock_key]
            assert await pod2.acquire_health_check_lock() is True
            return owner

        monkeypatch.setattr(store, "async_get_cache", get_with_interleaved_takeover)

        await pod1.release_health_check_lock()
        assert toctou_triggered is False
        # Atomic Lua release released pod 1's own lock in one operation without calling GET
        assert lock_key not in store.store
        # Now pod 2 acquires cleanly and a late duplicate release from pod 1 preserves pod 2's lock
        assert await pod2.acquire_health_check_lock() is True
        await pod1.release_health_check_lock()
        assert store.store.get(lock_key) == json.dumps("pod_2")

    @pytest.mark.asyncio
    async def test_perform_shared_health_check_stale_finally_preserves_new_pods_lock(self):
        """If pod 1's lock expires during perform_health_check and pod 2 acquires it, pod 1's finally keeps pod 2's lock."""
        store = _FakeRedisLockStore()
        pod1 = SharedHealthCheckManager(redis_cache=store, lock_ttl=1)
        pod2 = SharedHealthCheckManager(redis_cache=store, lock_ttl=60)
        pod1.pod_id = "pod_1"
        pod2.pod_id = "pod_2"
        lock_key = SharedHealthCheckManager.get_health_check_lock_key()

        async def slow_health_check(**kwargs):
            # Simulate pod 1's lock expiring mid-run and pod 2 taking over
            del store.store[lock_key]
            assert await pod2.acquire_health_check_lock() is True
            return ([{"model": "m1"}], [], {})

        with patch(
            "litellm.proxy.health_check_utils.shared_health_check_manager.perform_health_check",
            side_effect=slow_health_check,
        ):
            healthy, unhealthy, _ = await pod1.perform_shared_health_check(
                model_list=[{"model_name": "m1"}],
                details=True,
            )

        assert healthy == [{"model": "m1"}]
        assert unhealthy == []
        # Pod 2's lock must survive pod 1's finally release_health_check_lock()
        assert store.store.get(lock_key) == json.dumps("pod_2")

    @pytest.mark.asyncio
    async def test_release_health_check_lock_with_namespaced_redis_cache(self, monkeypatch):
        """Real RedisCache integration: verifies namespace prefixing and json.dumps alignment."""
        monkeypatch.setenv("REDIS_HOST", "localhost")
        fake_client = _FakeAsyncRedisClient()
        redis_cache = RedisCache(namespace="health_ns")

        with patch.object(redis_cache, "init_async_client", return_value=fake_client):
            pod1 = SharedHealthCheckManager(redis_cache=redis_cache, lock_ttl=1)
            pod2 = SharedHealthCheckManager(redis_cache=redis_cache, lock_ttl=60)
            pod1.pod_id = "pod_ns_1"
            pod2.pod_id = "pod_ns_2"

            assert await pod1.acquire_health_check_lock() is True
            assert fake_client.store == {"health_ns:health_check_lock": json.dumps("pod_ns_1")}

            # Simulate TTL expiry and pod 2 taking the lock
            del fake_client.store["health_ns:health_check_lock"]
            assert await pod2.acquire_health_check_lock() is True
            assert fake_client.store == {"health_ns:health_check_lock": json.dumps("pod_ns_2")}

            # Stale release from pod 1 preserves pod 2's namespaced lock
            await pod1.release_health_check_lock()
            assert fake_client.store == {"health_ns:health_check_lock": json.dumps("pod_ns_2")}

            # Active owner pod 2 releases the namespaced lock atomically
            await pod2.release_health_check_lock()
            assert fake_client.store == {}
            assert fake_client.delete_calls == 0
            assert fake_client.script_calls == 2
