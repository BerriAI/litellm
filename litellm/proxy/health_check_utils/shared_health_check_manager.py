import asyncio
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_cache import RedisCache, log_redis_failure
from litellm.constants import (
    DEFAULT_SHARED_HEALTH_CHECK_LOCK_TTL,
    DEFAULT_SHARED_HEALTH_CHECK_TTL,
    HEALTH_CHECKS_TARGET,
)
from litellm.litellm_core_utils.core_helpers import has_attributes, int_of
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy.health_check import perform_health_check

if TYPE_CHECKING:
    from litellm.router import Router


@with_config(ConfigDict(extra="allow", strict=True))
class _CachedHealthCheckResults(TypedDict):
    healthy_endpoints: NotRequired[ReadOnly[list[Mapping[str, object]]]]
    unhealthy_endpoints: NotRequired[ReadOnly[list[Mapping[str, object]]]]
    timestamp: NotRequired[ReadOnly[int | float]]
    checked_by: NotRequired[ReadOnly[object]]


_CACHED_HEALTH_CHECK_RESULTS: Final = TypeAdapter(_CachedHealthCheckResults)


class _LuaScriptRegistry(Protocol):
    def async_register_script(self, script: str) -> Callable[..., Awaitable[object]]: ...


class SharedHealthCheckManager:
    """
    Manager for coordinating health checks across multiple pods using Redis.

    This class implements a shared health check state mechanism that:
    - Prevents duplicate health checks across pods
    - Caches health check results with configurable TTL
    - Uses Redis locks to ensure only one pod runs health checks at a time
    - Allows other pods to read cached results instead of running redundant checks
    """

    _COMPARE_AND_DELETE_LOCK_SCRIPT: Final = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""

    def __init__(
        self,
        redis_cache: RedisCache | None = None,
        health_check_ttl: int = DEFAULT_SHARED_HEALTH_CHECK_TTL,
        lock_ttl: int = DEFAULT_SHARED_HEALTH_CHECK_LOCK_TTL,
    ) -> None:
        self.redis_cache = redis_cache
        self.health_check_ttl = health_check_ttl
        self.lock_ttl = lock_ttl
        self.pod_id = f"pod_{int(time.time() * 1000)}"
        self._release_lock_script: Callable[..., Awaitable[object]] | None = None

    @staticmethod
    def get_health_check_lock_key() -> str:
        """Get the Redis key for health check lock."""
        return "health_check_lock"

    @staticmethod
    def get_health_check_cache_key() -> str:
        """Get the Redis key for health check results cache."""
        return "health_check_results"

    @with_service_target(HEALTH_CHECKS_TARGET)
    async def acquire_health_check_lock(self) -> bool:
        """
        Attempt to acquire the global health check lock.

        Returns:
            bool: True if lock was acquired, False otherwise
        """
        if self.redis_cache is None:
            verbose_proxy_logger.debug("redis_cache is None, skipping lock acquisition")
            return False

        try:
            lock_key: Final = self.get_health_check_lock_key()
            acquired: Final = await self.redis_cache.async_set_cache(
                lock_key,
                self.pod_id,
                nx=True,  # Only set if key doesn't exist
                ttl=self.lock_ttl,
            )

            if acquired:
                verbose_proxy_logger.info("Pod %s acquired health check lock", self.pod_id)
            else:
                verbose_proxy_logger.debug("Pod %s failed to acquire health check lock", self.pod_id)

            return bool(acquired)
        except Exception as e:
            verbose_proxy_logger.error("Error acquiring health check lock: %s", str(e))
            return False

    @with_service_target(HEALTH_CHECKS_TARGET)
    async def release_health_check_lock(self) -> None:
        """Release the global health check lock if this pod still owns it."""
        if self.redis_cache is None:
            return

        try:
            lock_key: Final = self.get_health_check_lock_key()
            deleted: Final = await self._compare_and_delete_lock(lock_key=lock_key)
            if deleted == 1:
                verbose_proxy_logger.info("Pod %s released health check lock", self.pod_id)
            else:
                verbose_proxy_logger.debug(
                    "Pod %s did not release health check lock (lock missing or owned by another pod)",
                    self.pod_id,
                )
        except Exception as e:  # noqa: BLE001  # Redis and custom cache backends raise heterogeneous errors
            log_redis_failure(verbose_proxy_logger, logging.ERROR, "Error releasing health check lock", e)

    @with_service_target(HEALTH_CHECKS_TARGET)
    async def _compare_and_delete_lock(self, lock_key: str) -> int:
        """Atomically delete lock_key only if this pod still owns it.

        Uses a Redis Lua compare-and-delete script whenever the cache exposes
        synchronous script registration (``RedisCache.async_register_script``).
        If Lua execution fails on a script-capable cache, resets the cached
        handle and returns 0 without falling back to non-atomic GET+DEL, so a
        stale holder can never delete a lock reacquired by another pod.
        Falls back to GET+DEL only for cache implementations that do not expose
        script registration.
        """
        if self.redis_cache is None:
            return 0

        script_register: Final = (
            self.redis_cache.async_register_script
            if has_attributes(self.redis_cache, _LuaScriptRegistry, "async_register_script")
            else None
        )
        if callable(script_register) and not inspect.iscoroutinefunction(script_register):
            try:
                if self._release_lock_script is None:
                    self._release_lock_script = script_register(self._COMPARE_AND_DELETE_LOCK_SCRIPT)
                # acquire_health_check_lock stores pod_id via async_set_cache,
                # which JSON-encodes values; compare against the same encoding.
                result: Final = await self._release_lock_script(
                    keys=[lock_key],
                    args=[json.dumps(self.pod_id)],
                )
                return int_of(result or 0)
            except Exception as e:  # noqa: BLE001  # refuse non-atomic fallback; GET+DEL could delete another pod's reacquired lock
                self._release_lock_script = None
                log_redis_failure(
                    verbose_proxy_logger,
                    logging.WARNING,
                    f"Lua compare-and-delete failed for lock_key={lock_key}; refusing non-atomic lock release",
                    e,
                )
                return 0

        raw_owner: Final = await self.redis_cache.async_get_cache(lock_key)
        current_owner: Final = raw_owner.decode("utf-8") if isinstance(raw_owner, bytes) else raw_owner
        if current_owner != self.pod_id:
            return 0
        deleted: Final = await self.redis_cache.async_delete_cache(lock_key)
        return 0 if deleted == 0 else int_of(deleted or 1)

    @with_service_target(HEALTH_CHECKS_TARGET)
    async def get_cached_health_check_results(self) -> _CachedHealthCheckResults | None:
        """
        Get cached health check results from Redis.

        Returns:
            Optional[Dict]: Cached health check results or None if not found/expired
        """
        if self.redis_cache is None:
            return None

        try:
            cache_key: Final = self.get_health_check_cache_key()
            cached_data: Final = await self.redis_cache.async_get_cache(cache_key)

            if cached_data is None:
                return None

            # Parse the cached data
            cached_results: Final = _CACHED_HEALTH_CHECK_RESULTS.validate_python(
                json.loads(cached_data) if isinstance(cached_data, str) else cached_data
            )

            # Check if the cache is still valid
            cache_timestamp: Final = cached_results.get("timestamp", 0)
            current_time: Final = time.time()

            if current_time - cache_timestamp > self.health_check_ttl:
                verbose_proxy_logger.debug("Cached health check results expired")
                return None

            verbose_proxy_logger.debug("Using cached health check results")
            return cached_results

        except Exception as e:
            verbose_proxy_logger.error("Error getting cached health check results: %s", str(e))
            return None

    @with_service_target(HEALTH_CHECKS_TARGET)
    async def cache_health_check_results(
        self,
        healthy_endpoints: Sequence[Mapping[str, object]],
        unhealthy_endpoints: Sequence[Mapping[str, object]],
    ) -> None:
        """
        Cache health check results in Redis.

        Args:
            healthy_endpoints: List of healthy endpoints
            unhealthy_endpoints: List of unhealthy endpoints
        """
        if self.redis_cache is None:
            return

        try:
            cache_data: Final = {
                "healthy_endpoints": healthy_endpoints,
                "unhealthy_endpoints": unhealthy_endpoints,
                "healthy_count": len(healthy_endpoints),
                "unhealthy_count": len(unhealthy_endpoints),
                "timestamp": time.time(),
                "checked_by": self.pod_id,
            }

            cache_key: Final = self.get_health_check_cache_key()
            await self.redis_cache.async_set_cache(
                cache_key,
                safe_dumps(cache_data),
                ttl=self.health_check_ttl,
            )

            verbose_proxy_logger.info(
                "Cached health check results for %d healthy and %d unhealthy endpoints",
                len(healthy_endpoints),
                len(unhealthy_endpoints),
            )

        except Exception as e:
            verbose_proxy_logger.error("Error caching health check results: %s", str(e))

    @with_service_target(HEALTH_CHECKS_TARGET)
    async def perform_shared_health_check(
        self,
        model_list: list[Mapping[str, object]],
        details: bool = True,
        max_concurrency: int | None = None,
        health_check_skip_disabled_background_models: bool = False,
        router: "Router | None" = None,
    ) -> tuple[list[Mapping[str, object]], list[Mapping[str, object]], dict[str, object]]:
        """
        Perform health check with shared state coordination.

        This method:
        1. First checks if there are recent cached results
        2. If no recent cache, tries to acquire lock to run health check
        3. If lock acquired, runs health check and caches results
        4. If lock not acquired, waits briefly and tries to get cached results again
        5. Falls back to running health check locally if no cache available

        Args:
            model_list: List of models to check
            details: Whether to include detailed information
            max_concurrency: Optional limit on concurrent health check requests
            health_check_skip_disabled_background_models: Remove models with disable_background_health_check: true

        Returns:
            Tuple of (healthy_endpoints, unhealthy_endpoints)
        """
        # First, try to get cached results
        cached_results = await self.get_cached_health_check_results()
        if cached_results is not None:
            return (
                cached_results.get("healthy_endpoints", []),
                cached_results.get("unhealthy_endpoints", []),
                {},
            )

        # No recent cache, try to acquire lock
        lock_acquired: Final = await self.acquire_health_check_lock()

        if lock_acquired:
            try:
                # We have the lock, run health check
                verbose_proxy_logger.info(
                    "Pod %s running health check for %d models",
                    self.pod_id,
                    len(model_list),
                )

                (
                    healthy_endpoints,
                    unhealthy_endpoints,
                    exceptions_by_model_id,
                ) = await perform_health_check(
                    model_list=model_list,
                    details=details,
                    max_concurrency=max_concurrency,
                    health_check_skip_disabled_background_models=health_check_skip_disabled_background_models,
                    router=router,
                )

                # Cache the results
                await self.cache_health_check_results(healthy_endpoints, unhealthy_endpoints)

                return healthy_endpoints, unhealthy_endpoints, exceptions_by_model_id

            finally:
                # Always release the lock
                await self.release_health_check_lock()
        else:
            # If Redis is not configured, skip polling — there is no cache
            # to wait for.
            if self.redis_cache is None:
                return await perform_health_check(
                    model_list=model_list,
                    details=details,
                    max_concurrency=max_concurrency,
                    health_check_skip_disabled_background_models=health_check_skip_disabled_background_models,
                    router=router,
                )

            # Lock not acquired — poll for cached results until the lock
            # holder finishes or the lock expires, rather than falling back
            # to a redundant local health check after only 2 seconds.
            verbose_proxy_logger.debug("Pod %s waiting for other pod to complete health check", self.pod_id)

            poll_interval: Final = 5  # seconds between cache checks
            max_wait: Final = self.lock_ttl  # wait at most as long as the lock can live
            elapsed = 0

            while elapsed < max_wait:
                await asyncio.sleep(poll_interval)
                elapsed += poll_interval

                cached_results = await self.get_cached_health_check_results()
                if cached_results is not None:
                    verbose_proxy_logger.info(
                        "Pod %s using cached health check results after waiting %ds",
                        self.pod_id,
                        elapsed,
                    )
                    return (
                        cached_results.get("healthy_endpoints", []),
                        cached_results.get("unhealthy_endpoints", []),
                        {},
                    )

                # Check if the lock is still held — if it was released without
                # caching (e.g. the holder crashed), stop waiting early.
                try:
                    lock_key = self.get_health_check_lock_key()
                    current_owner = await self.redis_cache.async_get_cache(lock_key)
                    if current_owner is None:
                        verbose_proxy_logger.debug(
                            "Pod %s detected lock released without cache, stopping wait",
                            self.pod_id,
                        )
                        break
                except Exception:
                    # Redis hiccup — continue polling rather than crashing out
                    pass

            # Exhausted wait — fall back to local health check
            verbose_proxy_logger.warning(
                "Pod %s falling back to local health check after waiting %ds (no cache available)",
                self.pod_id,
                elapsed,
            )

            return await perform_health_check(
                model_list=model_list,
                details=details,
                max_concurrency=max_concurrency,
                health_check_skip_disabled_background_models=health_check_skip_disabled_background_models,
                router=router,
            )

    @with_service_target(HEALTH_CHECKS_TARGET)
    async def is_health_check_in_progress(self) -> bool:
        """
        Check if a health check is currently in progress by another pod.

        Returns:
            bool: True if health check is in progress, False otherwise
        """
        if self.redis_cache is None:
            return False

        try:
            lock_key: Final = self.get_health_check_lock_key()
            current_owner: Final = await self.redis_cache.async_get_cache(lock_key)
            return current_owner is not None and current_owner != self.pod_id
        except Exception as e:
            verbose_proxy_logger.error("Error checking health check lock status: %s", str(e))
            return False

    @with_service_target(HEALTH_CHECKS_TARGET)
    async def get_health_check_status(self) -> dict[str, object]:
        """
        Get the current status of health check coordination.

        Returns:
            Dict containing status information
        """
        status: Final[dict[str, object]] = {
            "pod_id": self.pod_id,
            "redis_available": self.redis_cache is not None,
            "lock_ttl": self.lock_ttl,
            "cache_ttl": self.health_check_ttl,
        }

        if self.redis_cache is not None:
            try:
                # Check if there's a current lock
                lock_key: Final = self.get_health_check_lock_key()
                current_owner: Final = await self.redis_cache.async_get_cache(lock_key)
                status["lock_owner"] = current_owner
                status["lock_in_progress"] = current_owner is not None

                # Check cache status
                cached_results: Final = await self.get_cached_health_check_results()
                status["cache_available"] = cached_results is not None
                if cached_results:
                    status["cache_age_seconds"] = time.time() - cached_results.get("timestamp", 0)
                    status["last_checked_by"] = cached_results.get("checked_by")

            except Exception as e:
                status["error"] = str(e)

        return status
