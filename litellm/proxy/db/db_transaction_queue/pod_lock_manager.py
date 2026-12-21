import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Final, Protocol, TypeAlias

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.caching.redis_cache import RedisCache, log_redis_failure
from litellm.constants import DEFAULT_CRON_JOB_LOCK_TTL_SECONDS
from litellm.litellm_core_utils.core_helpers import has_attributes, int_of
from litellm.proxy.db.db_transaction_queue.base_update_queue import service_logger_obj
from litellm.types.services import ServiceTypes

POD_LOCK_TARGET: Final = "pod_lock"

if TYPE_CHECKING:
    from litellm.proxy.utils import ProxyLogging as _ProxyLogging

    ProxyLogging: TypeAlias = _ProxyLogging
else:
    ProxyLogging = Any


class _LuaScriptRegistry(Protocol):
    def async_register_script(self, script: str) -> Callable[..., Awaitable[object]]: ...


class PodLockManager:
    """
    Manager for acquiring and releasing locks for cron jobs using Redis.

    Ensures that only one pod can run a cron job at a time.
    """

    _COMPARE_AND_DELETE_LOCK_SCRIPT = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""

    _COMPARE_AND_EXPIRE_LOCK_SCRIPT = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("expire", KEYS[1], tonumber(ARGV[2]))
else
    return 0
end
"""

    def __init__(self, redis_cache: RedisCache | None = None):
        self.pod_id = str(uuid.uuid4())
        self.redis_cache = redis_cache
        self._release_lock_script: Callable[..., Awaitable[object]] | None = None
        self._extend_lock_script: Callable[..., Awaitable[object]] | None = None

    @staticmethod
    def get_redis_lock_key(cronjob_id: str) -> str:
        return f"cronjob_lock:{cronjob_id}"

    @with_service_target(POD_LOCK_TARGET)
    async def acquire_lock(
        self,
        cronjob_id: str,
        ttl: int | None = None,
        allow_reentrant: bool = True,
    ) -> bool | None:
        """
        Attempt to acquire the lock for a specific cron job using Redis.
        Uses the SET command with NX and EX options to ensure atomicity.

        Args:
            cronjob_id: The ID of the cron job to lock
            ttl: Optional custom TTL in seconds. Defaults to DEFAULT_CRON_JOB_LOCK_TTL_SECONDS.
                 Use a longer TTL for jobs that may take longer than the default 60s
                 (e.g. key rotation with many keys).
            allow_reentrant: With the default True, a pod that already holds the lock
                 acquires it again (leader election semantics). Pass False when the live
                 lock marks work as already done for this window, so not even the holder
                 may redo it before the TTL expires.
        """
        if self.redis_cache is None:
            verbose_proxy_logger.debug("redis_cache is None, skipping acquire_lock")
            return None
        try:
            lock_ttl: Final = ttl or DEFAULT_CRON_JOB_LOCK_TTL_SECONDS
            verbose_proxy_logger.debug(
                "Pod %s attempting to acquire Redis lock for cronjob_id=%s (ttl=%ds)",
                self.pod_id,
                cronjob_id,
                lock_ttl,
            )
            # Try to set the lock key with the pod_id as its value, only if it doesn't exist (NX)
            # and with an expiration (EX) to avoid deadlocks.
            lock_key: Final = PodLockManager.get_redis_lock_key(cronjob_id)
            acquired: Final = await self.redis_cache.async_set_cache(
                lock_key,
                self.pod_id,
                nx=True,
                ttl=lock_ttl,
            )
            if acquired:
                verbose_proxy_logger.info(
                    "Pod %s successfully acquired Redis lock for cronjob_id=%s",
                    self.pod_id,
                    cronjob_id,
                )

                return True
            else:
                # Check if the current pod already holds the lock
                current_value = await self.redis_cache.async_get_cache(lock_key)
                if current_value is not None:
                    if isinstance(current_value, bytes):
                        current_value = current_value.decode("utf-8")
                    if current_value == self.pod_id and allow_reentrant:
                        verbose_proxy_logger.info(
                            "Pod %s already holds the Redis lock for cronjob_id=%s",
                            self.pod_id,
                            cronjob_id,
                        )
                        self._emit_acquired_lock_event(cronjob_id, self.pod_id)
                        return True
                    verbose_proxy_logger.info(
                        "Pod %s could not acquire lock for cronjob_id=%s, held by pod %s.",
                        self.pod_id,
                        cronjob_id,
                        current_value,
                    )
            return False
        except Exception as e:
            log_redis_failure(verbose_proxy_logger, logging.ERROR, f"Error acquiring Redis lock for {cronjob_id}", e)
            return False

    async def release_lock(
        self,
        cronjob_id: str,
    ):
        """
        Release the lock if the current pod holds it.
        Uses an atomic Lua compare-and-delete to prevent TOCTOU races where a
        stale owner could delete a newly reacquired lock.
        Falls back to GET + DEL for cache implementations that don't support
        script registration.
        """
        if self.redis_cache is None:
            verbose_proxy_logger.debug("redis_cache is None, skipping release_lock")
            return
        try:
            verbose_proxy_logger.debug(
                "Pod %s attempting to release Redis lock for cronjob_id=%s",
                self.pod_id,
                cronjob_id,
            )
            lock_key: Final = PodLockManager.get_redis_lock_key(cronjob_id)
            result: Final = await self._compare_and_delete_lock(lock_key=lock_key)
            if result == 1:
                verbose_proxy_logger.info(
                    "Pod %s successfully released Redis lock for cronjob_id=%s",
                    self.pod_id,
                    cronjob_id,
                )
                self._emit_released_lock_event(
                    cronjob_id=cronjob_id,
                    pod_id=self.pod_id,
                )
            else:
                verbose_proxy_logger.debug(
                    "Pod %s failed to release Redis lock for cronjob_id=%s (lock missing or held by another pod)",
                    self.pod_id,
                    cronjob_id,
                )
        except Exception as e:
            log_redis_failure(verbose_proxy_logger, logging.ERROR, f"Error releasing Redis lock for {cronjob_id}", e)

    async def extend_lock(
        self,
        cronjob_id: str,
        ttl: int,
    ) -> bool:
        """
        Extend the TTL of a lock if the current pod still owns it.
        Uses an atomic Lua compare-and-expire to avoid extending another pod's lock.
        Falls back to GET + SET for cache implementations that don't support
        script registration.
        """
        if self.redis_cache is None:
            verbose_proxy_logger.debug("redis_cache is None, skipping extend_lock")
            return False
        try:
            lock_key: Final = PodLockManager.get_redis_lock_key(cronjob_id)
            return await self._compare_and_expire_lock(lock_key=lock_key, ttl=max(1, ttl)) == 1
        except Exception as e:  # noqa: BLE001  # Redis client raises heterogeneous transport and circuit-breaker errors
            log_redis_failure(verbose_proxy_logger, logging.ERROR, f"Error extending Redis lock for {cronjob_id}", e)
            return False

    @with_service_target(POD_LOCK_TARGET)
    async def _compare_and_expire_lock(self, lock_key: str, ttl: int) -> int:
        script_register: Final = (
            self.redis_cache.async_register_script
            if self.redis_cache is not None
            and has_attributes(self.redis_cache, _LuaScriptRegistry, "async_register_script")
            else None
        )
        if callable(script_register):
            try:
                if self._extend_lock_script is None:
                    self._extend_lock_script = script_register(self._COMPARE_AND_EXPIRE_LOCK_SCRIPT)
                result: Final = await self._extend_lock_script(
                    keys=[lock_key], args=[json.dumps(self.pod_id), str(ttl)]
                )
                return int_of(result or 0)
            except Exception:  # noqa: BLE001  # fall back to GET+SET if Lua scripting is disabled or NOSCRIPT occurs
                self._extend_lock_script = None
                verbose_proxy_logger.warning(
                    "Lua compare-and-expire failed for lock_key=%s, falling back to GET+SET",
                    lock_key,
                )

        if self.redis_cache is None:
            return 0
        raw_value: Final = await self.redis_cache.async_get_cache(lock_key)
        owner_id: Final = raw_value.decode("utf-8") if isinstance(raw_value, bytes) else raw_value
        if owner_id != self.pod_id:
            return 0
        await self.redis_cache.async_set_cache(  # pyright: ignore[reportUnknownMemberType]  # RedisCache.async_set_cache accepts untyped **kwargs
            lock_key, self.pod_id, ttl=ttl
        )
        return 1

    @with_service_target(POD_LOCK_TARGET)
    async def _compare_and_delete_lock(self, lock_key: str) -> int:
        """
        Atomically delete lock key only if current pod owns it.

        Falls back to get/delete for non-RedisCache implementations that do not
        expose Lua script registration.
        """
        script_register: Final = (
            self.redis_cache.async_register_script
            if has_attributes(self.redis_cache, _LuaScriptRegistry, "async_register_script")
            else None
        )
        if callable(script_register):
            try:
                if self._release_lock_script is None:
                    self._release_lock_script = script_register(self._COMPARE_AND_DELETE_LOCK_SCRIPT)
                # acquire_lock stores the pod_id via async_set_cache, which
                # JSON-encodes the value; compare against the same encoding so
                # the Lua equality check matches and the lock is released
                result = await self._release_lock_script(keys=[lock_key], args=[json.dumps(self.pod_id)])
                return int_of(result or 0)
            except Exception:
                # Lua execution failed (e.g. Redis restart cleared loaded scripts,
                # or scripting is disabled). Reset cached script handle and fall
                # through to the GET + DEL fallback so the lock is still released.
                self._release_lock_script = None
                verbose_proxy_logger.warning(
                    "Lua compare-and-delete failed for lock_key=%s, falling back to GET+DEL",
                    lock_key,
                )

        current_value = await self.redis_cache.async_get_cache(lock_key)
        if isinstance(current_value, bytes):
            current_value = current_value.decode("utf-8")
        if current_value != self.pod_id:
            return 0
        result = await self.redis_cache.async_delete_cache(lock_key)
        return int(result or 0)

    @staticmethod
    def _emit_acquired_lock_event(cronjob_id: str, pod_id: str):
        asyncio.create_task(
            service_logger_obj.async_service_success_hook(
                service=ServiceTypes.POD_LOCK_MANAGER,
                duration=DEFAULT_CRON_JOB_LOCK_TTL_SECONDS,
                call_type="_emit_acquired_lock_event",
                event_metadata={
                    "gauge_labels": f"{cronjob_id}:{pod_id}",
                    "gauge_value": 1,
                },
            )
        )

    @staticmethod
    def _emit_released_lock_event(cronjob_id: str, pod_id: str):
        asyncio.create_task(
            service_logger_obj.async_service_success_hook(
                service=ServiceTypes.POD_LOCK_MANAGER,
                duration=DEFAULT_CRON_JOB_LOCK_TTL_SECONDS,
                call_type="_emit_released_lock_event",
                event_metadata={
                    "gauge_labels": f"{cronjob_id}:{pod_id}",
                    "gauge_value": 0,
                },
            )
        )
