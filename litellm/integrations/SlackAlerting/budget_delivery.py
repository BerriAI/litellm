"""Per-destination budget delivery with bounded admission and best-effort Redis leases."""

import asyncio
import hashlib
import time
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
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
_QUEUED_ALERTS: Final[TypeAdapter[tuple[str | None, ...]]] = TypeAdapter(tuple[str | None, ...])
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


class _DigestCommands(Protocol):
    def zadd(self, name: str, mapping: Mapping[str, float], nx: bool = False, xx: bool = False) -> Awaitable[int]: ...

    def zrangebyscore(self, name: str, min: str, max: float, start: int, num: int) -> Awaitable[object]: ...

    def zrem(self, name: str, *values: str) -> Awaitable[int]: ...

    def hsetnx(self, name: str, key: str, value: str) -> Awaitable[int]: ...

    def hmget(self, name: str, keys: Sequence[str]) -> Awaitable[object]: ...

    def hdel(self, name: str, *keys: str) -> Awaitable[int]: ...


@contextmanager
def _digest_queue_outage() -> Generator[None, None, None]:
    try:
        with service_target(_TARGET):
            yield
    except Exception:  # noqa: BLE001  # a Redis outage delays the digest without logging credentials
        verbose_proxy_logger.warning("Budget digest queue unavailable; the digest waits for the next attempt")


@dataclass(frozen=True, slots=True)
class RedisDigestQueue:
    """Digest alerts waiting for Slack, in Redis so any worker can deliver one and a restart keeps them.

    A sorted set orders receipts by when each is next due and a hash holds each alert's text.
    """

    redis: RedisCache

    def _store(self) -> tuple[_DigestCommands, str, str]:
        client: Final[_DigestCommands] = self.redis.init_async_client()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportAssignmentType]  # litellm redis wrapper is untyped
        namespaced: Final = self.redis.check_and_fix_namespace
        return client, namespaced(key="budget_alert_digests:due"), namespaced(key="budget_alert_digests:alerts")

    async def put(self, receipt: str, due: float, alert: str) -> None:
        with _digest_queue_outage():
            client, due_key, alerts_key = self._store()
            await client.hsetnx(alerts_key, receipt, alert)  # text first, so an interrupted put is finished by the next
            await client.zadd(due_key, {receipt: due}, nx=True)

    async def due(self, now: float) -> tuple[tuple[str, str], ...]:
        with _digest_queue_outage():
            client, due_key, alerts_key = self._store()
            receipts: Final = _DUE_DIGESTS.validate_python(
                await client.zrangebyscore(due_key, "-inf", now, 0, _MAX_PENDING)
            )
            alerts: Final = _QUEUED_ALERTS.validate_python(await client.hmget(alerts_key, receipts) if receipts else ())
            return tuple((receipt, alert or "") for receipt, alert in zip(receipts, alerts, strict=True))
        return ()

    async def defer(self, receipt: str, due: float) -> None:
        with _digest_queue_outage():
            client, due_key, _ = self._store()
            await client.zadd(due_key, {receipt: due}, xx=True)

    async def remove(self, receipt: str) -> None:
        with _digest_queue_outage():
            client, due_key, alerts_key = self._store()
            await client.hdel(alerts_key, receipt)
            await client.zrem(due_key, receipt)


class MemoryDigestQueue:
    """The same queue for a proxy without Redis: it serves one process and does not survive a restart."""

    def __init__(self) -> None:
        self._alerts: Final[dict[str, tuple[float, str]]] = {}  # mutable-ok: pending digests, removed when delivered

    async def put(self, receipt: str, due: float, alert: str) -> None:
        self._alerts.setdefault(receipt, (due, alert))

    async def due(self, now: float) -> tuple[tuple[str, str], ...]:
        return tuple((receipt, alert) for receipt, (due, alert) in self._alerts.items() if due <= now)[:_MAX_PENDING]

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

    async def already_sent(self, key: str) -> bool:
        try:
            with service_target(_TARGET):
                expiry: Final = _MARKER.validate_python(
                    await self._cache.async_get_cache(key=key, _accept_entry=self._unexpired)
                )
            return self._unexpired(expiry)
        except Exception:  # noqa: BLE001  # a broken marker cache must not prevent a best-effort alert
            verbose_proxy_logger.warning("Budget alert marker read failed")
            return False

    @staticmethod
    def _unexpired(expiry: float | None) -> bool:
        return expiry is not None and expiry > time.time()

    async def _mark(self, key: str, ttl: float) -> None:
        try:
            with service_target(_TARGET):
                await self._cache.async_set_cache(key=key, value=time.time() + ttl, ttl=ttl)
        except Exception:  # noqa: BLE001  # delivery already succeeded; failed persistence can only cause a duplicate
            verbose_proxy_logger.warning("Budget alert marker write failed")
