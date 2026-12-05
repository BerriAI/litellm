"""Per-destination budget delivery with bounded admission and best-effort Redis leases."""

import asyncio
import hashlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final, Literal, Protocol, TypeAlias
from uuid import uuid4

from pydantic import TypeAdapter

from litellm._internal_context import service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_cache import RedisCache

DeliveryOutcome: TypeAlias = Literal["sent", "skipped", "failed"]
DestinationSender: TypeAlias = Callable[[], Awaitable[DeliveryOutcome]]
LeaseOutcome: TypeAlias = Literal["acquired", "contended", "unavailable"]
RenewalOutcome: TypeAlias = Literal["renewed", "lost", "unavailable"]

_MARKER: Final[TypeAdapter[float | None]] = TypeAdapter(float | None)
_ACQUIRED: Final[TypeAdapter[Literal[0, 1]]] = TypeAdapter(Literal[0, 1])
_DUE_DIGESTS: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])
_LEASE_SECONDS: Final = 120
_RENEW_SECONDS: Final = 30
_MAX_PENDING: Final = 128
_TARGET: Final = "budget_alert_delivery"
_ACQUIRE: Final = """
if redis.call('set', KEYS[1], ARGV[1], 'NX', 'PX', ARGV[2]) then return 1 end
return 0
"""
_RELEASE: Final = """
if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) end
return 0
"""
_RENEW: Final = """
if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('pexpire', KEYS[1], ARGV[2]) end
return 0
"""


_PUT_DIGEST: Final = """
if redis.call('zadd', KEYS[1], 'NX', ARGV[1], ARGV[2]) == 1 then redis.call('hset', KEYS[2], ARGV[2], ARGV[3]) end
if redis.call('ttl', KEYS[1]) < tonumber(ARGV[4]) then
  redis.call('expire', KEYS[1], ARGV[4])
  redis.call('expire', KEYS[2], ARGV[4])
end
return 1
"""
_DUE_DIGESTS_SCRIPT: Final = """
local alerts = {}
for index, receipt in ipairs(redis.call('zrangebyscore', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, ARGV[2])) do
  alerts[2 * index - 1] = receipt
  alerts[2 * index] = redis.call('hget', KEYS[2], receipt) or ''
end
return alerts
"""
_DEFER_DIGEST: Final = "return redis.call('zadd', KEYS[1], 'XX', ARGV[1], ARGV[2])"
_REMOVE_DIGEST: Final = "redis.call('hdel', KEYS[2], ARGV[1]) return redis.call('zrem', KEYS[1], ARGV[1])"


@dataclass(frozen=True, slots=True)
class RedisDigestQueue:
    """One webhook's digest alerts waiting for Slack, in Redis so any worker can deliver one and a restart keeps them.

    A sorted set orders receipts by when each is next due and a hash holds each alert's text. Every change
    runs as one script, so a receipt is always in both or in neither.
    """

    redis: RedisCache
    webhook: str

    async def _run(self, script: str, *args: str | float) -> object:
        keys: Final = tuple(f"{{budget_alert_digests:{self.webhook}}}:{part}" for part in ("due", "alerts"))
        try:
            with service_target(_TARGET):
                return await self.redis.async_register_script(script)(keys=keys, args=args)
        except Exception:  # noqa: BLE001  # a Redis outage delays the digest without logging credentials
            verbose_proxy_logger.debug("Budget digest queue unavailable; the digest waits for the next attempt")
            return None

    async def put(self, receipt: str, due: float, alert: str, lifetime: int) -> bool:
        queued: Final = await self._run(_PUT_DIGEST, due, receipt, alert, lifetime) is not None
        if not queued:
            verbose_proxy_logger.warning("Budget digest could not be queued; the next refused request queues it")
        return queued

    async def due(self, now: float) -> tuple[tuple[str, str], ...]:
        alerts: Final = _DUE_DIGESTS.validate_python(await self._run(_DUE_DIGESTS_SCRIPT, now, _MAX_PENDING) or ())
        return tuple(zip(alerts[::2], alerts[1::2], strict=True))

    async def defer(self, receipt: str, due: float) -> None:
        await self._run(_DEFER_DIGEST, due, receipt)

    async def remove(self, receipt: str) -> None:
        await self._run(_REMOVE_DIGEST, receipt)


class MemoryDigestQueue:
    """The same queue for a proxy without Redis: it serves one process and does not survive a restart."""

    def __init__(self) -> None:
        self._alerts: Final[dict[str, tuple[float, str]]] = {}  # mutable-ok: pending digests, removed when delivered

    async def put(self, receipt: str, due: float, alert: str, lifetime: int) -> bool:
        self._alerts.setdefault(receipt, (due, alert))
        return True

    async def due(self, now: float) -> tuple[tuple[str, str], ...]:
        waiting: Final = sorted((due, receipt, alert) for receipt, (due, alert) in self._alerts.items() if due <= now)
        return tuple((receipt, alert) for _, receipt, alert in waiting[:_MAX_PENDING])

    async def defer(self, receipt: str, due: float) -> None:
        if receipt in self._alerts:
            self._alerts[receipt] = (due, self._alerts[receipt][1])

    async def remove(self, receipt: str) -> None:
        self._alerts.pop(receipt, None)


DigestQueue: TypeAlias = RedisDigestQueue | MemoryDigestQueue


class DeliveryLease(Protocol):
    async def acquire(self, key: str, owner: str, ttl: float) -> LeaseOutcome: ...

    async def renew(self, key: str, owner: str, ttl: float) -> RenewalOutcome: ...

    async def release(self, key: str, owner: str) -> None: ...


class DeliveryMarkerCache(Protocol):
    async def async_get_cache(self, key: str, *, _accept_entry: Callable[[float | None], bool]) -> float | None: ...

    async def async_set_cache(self, key: str, value: float, *, ttl: float) -> None: ...


@dataclass(frozen=True, slots=True)
class RedisDeliveryLease:
    redis: RedisCache

    @staticmethod
    def _key(key: str) -> str:
        return "budget_alert_lease:" + hashlib.sha256(key.encode()).hexdigest()

    async def acquire(self, key: str, owner: str, ttl: float) -> LeaseOutcome:
        try:
            with service_target(_TARGET):
                acquired: Final = _ACQUIRED.validate_python(
                    await self.redis.async_register_script(_ACQUIRE)(
                        keys=(self._key(key),), args=(owner, max(1, int(ttl * 1000)))
                    )
                )
        except Exception:  # noqa: BLE001  # Redis unavailability permits best-effort delivery without logging credentials
            verbose_proxy_logger.warning(
                "Budget alert lease unavailable; attempting delivery without Redis coordination"
            )
            return "unavailable"
        return "acquired" if acquired == 1 else "contended"

    async def release(self, key: str, owner: str) -> None:
        try:
            with service_target(_TARGET):
                await self.redis.async_register_script(_RELEASE)(keys=(self._key(key),), args=(owner,))
        except Exception:  # noqa: BLE001  # leave the lease to expire rather than fall back to a non-atomic delete
            verbose_proxy_logger.warning("Budget alert lease release failed; leaving it to expire")

    async def renew(self, key: str, owner: str, ttl: float) -> RenewalOutcome:
        try:
            with service_target(_TARGET):
                renewed: Final = _ACQUIRED.validate_python(
                    await self.redis.async_register_script(_RENEW)(
                        keys=(self._key(key),), args=(owner, max(1, int(ttl * 1000)))
                    )
                )
        except Exception:  # noqa: BLE001  # renewal outages retain best-effort sending without exposing credentials
            verbose_proxy_logger.warning("Budget alert lease renewal unavailable; delivery remains best effort")
            return "unavailable"
        return "renewed" if renewed == 1 else "lost"


class BudgetDelivery:
    """Keep one instance per dispatcher. At most 128 active or waiting destinations are retained.

    Admission precedes lease acquisition. Contention and overload skip without a receipt.
    Acquired leases renew every 30 seconds. Outages or ownership loss leave sending best effort, allowing duplicates.
    Successful handoffs store their expiry, so a Redis marker backfilled into memory cannot extend the reminder.
    Cancellation stops renewal and releases ownership, but cannot stop an underlying SMTP thread.
    """

    def __init__(
        self,
        cache: DeliveryMarkerCache,
        *,
        max_concurrent: int = 8,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be positive")
        self._cache: Final = cache
        self._slots: Final = asyncio.Semaphore(max_concurrent)
        self._sleep: Final = sleep
        self._sending: Final[set[str]] = set()  # mutable-ok: active destinations, removed on every completion path

    async def deliver(
        self,
        *,
        key: str,
        send: DestinationSender,
        ttl: float,
        lease: DeliveryLease | None = None,
    ) -> DeliveryOutcome:
        if key in self._sending or len(self._sending) >= _MAX_PENDING:
            return "skipped"
        self._sending.add(key)
        try:
            async with self._slots:
                if await self.already_sent(key):
                    return "skipped"
                owner: Final = str(uuid4())
                try:
                    acquisition: Final = await lease.acquire(key, owner, _LEASE_SECONDS) if lease else "unavailable"
                    if acquisition == "contended":
                        return "skipped"
                    renewal: Final = (
                        asyncio.create_task(self._renew(lease, key, owner))
                        if lease is not None and acquisition == "acquired"
                        else None
                    )
                    try:
                        if await self.already_sent(key):
                            return "skipped"
                        outcome: Final = await send()
                        if outcome == "sent":
                            await self._mark(key, ttl)
                        return outcome
                    finally:
                        if renewal is not None:
                            renewal.cancel()
                            await asyncio.gather(renewal, return_exceptions=True)
                finally:
                    if lease is not None:
                        try:
                            await lease.release(key, owner)
                        except Exception:  # noqa: BLE001  # cleanup failure must not replace a successful handoff
                            verbose_proxy_logger.warning("Budget alert lease release failed; leaving it to expire")
        except Exception:  # noqa: BLE001  # isolate destination failures without logging URLs or exception text
            verbose_proxy_logger.error("Budget alert destination delivery failed")
            return "failed"
        finally:
            self._sending.discard(key)

    async def _renew(self, lease: DeliveryLease, key: str, owner: str) -> None:
        while True:
            await self._sleep(_RENEW_SECONDS)
            try:
                if await asyncio.wait_for(lease.renew(key, owner, _LEASE_SECONDS), timeout=_RENEW_SECONDS) == "lost":
                    verbose_proxy_logger.warning("Budget alert lease ownership lost; delivery remains best effort")
                    return
            except Exception:  # noqa: BLE001  # renewal failures must neither cancel the send nor expose secrets
                verbose_proxy_logger.warning("Budget alert lease renewal failed; delivery remains best effort")

    async def sent_until(self, key: str) -> float:
        """When this key's sent marker expires, or 0 when nothing was sent in the reminder window."""
        try:
            with service_target(_TARGET):
                expiry: Final = _MARKER.validate_python(
                    await self._cache.async_get_cache(key=key, _accept_entry=self._unexpired)
                )
            return expiry if expiry is not None and self._unexpired(expiry) else 0.0
        except Exception:  # noqa: BLE001  # a broken marker cache must not prevent a best-effort alert
            verbose_proxy_logger.warning("Budget alert marker read failed")
            return 0.0

    async def already_sent(self, key: str) -> bool:
        return await self.sent_until(key) > 0

    @staticmethod
    def _unexpired(expiry: float | None) -> bool:
        return expiry is not None and expiry > time.time()

    async def _mark(self, key: str, ttl: float) -> None:
        try:
            with service_target(_TARGET):
                await self._cache.async_set_cache(key=key, value=time.time() + ttl, ttl=ttl)
        except Exception:  # noqa: BLE001  # delivery already succeeded; failed persistence can only cause a duplicate
            verbose_proxy_logger.warning("Budget alert marker write failed")
