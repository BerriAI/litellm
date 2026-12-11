"""Bounded, per-destination delivery of pending Slack budget reminders."""

import asyncio
import hashlib
import math
import random
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import groupby, islice
from typing import Final

from litellm._internal_context import service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.dual_cache import DualCache

from .budget_delivery import BudgetDelivery, DeliveryOutcome, RateLimited, RedisDeliveryLease


@dataclass(frozen=True, slots=True)
class _Digest:
    receipt: str
    url: str
    text: str
    due: float
    failures: int = 0


class BudgetDigestQueue:
    def __init__(self, cache: DualCache, delivery: BudgetDelivery) -> None:
        self._cache: Final = cache
        self._delivery: Final = delivery
        self._pending: Final[OrderedDict[str, _Digest]] = OrderedDict()  # mutable-ok: bounded FIFO of undelivered items
        self._lock: Final = asyncio.Lock()

    async def enqueue(self, identity: str, url: str, text: str, interval: int, capacity: int) -> None:
        receipt: Final = f"{identity}:slack_digest:{hashlib.sha256(url.encode()).hexdigest()}"
        if capacity <= 0 or receipt in self._pending:
            return
        due: Final = time.time() + interval
        if await self._delivery.sent_until(receipt) > due or receipt in self._pending:
            return
        while len(self._pending) >= capacity:
            self._pending.popitem(last=False)
            verbose_proxy_logger.warning("Budget digest queue full, dropping oldest digest")
        self._pending[receipt] = _Digest(receipt, url, text, due)

    async def flush(
        self, urls: Collection[str], send: Callable[[str, str], Awaitable[DeliveryOutcome]], ttl: int
    ) -> None:
        if self._lock.locked() or not self._pending:
            return
        async with self._lock:
            now: Final = time.time()
            for receipt in tuple(self._pending):
                if self._pending[receipt].url not in urls:
                    del self._pending[receipt]
            due: Final = tuple(islice((item for item in self._pending.values() if item.due <= now), 128))
            groups: Final = groupby(sorted(due, key=lambda item: item.url), key=lambda item: item.url)
            await asyncio.gather(*(self._flush_webhook(url, tuple(items), send, ttl) for url, items in groups))

    async def _flush_webhook(
        self, url: str, items: Sequence[_Digest], send: Callable[[str, str], Awaitable[DeliveryOutcome]], ttl: int
    ) -> None:
        cooldown_key: Final = "budget_slack_retry:" + hashlib.sha256(url.encode()).hexdigest()
        deadline: Final = await self._delivery.sent_until(cooldown_key)
        if deadline:
            for item in items:
                self._defer(item, deadline)
            return
        redis: Final = self._cache.redis_cache
        lease: Final = RedisDeliveryLease(redis) if redis is not None else None
        for item in items:
            if self._pending.get(item.receipt) is not item:
                continue
            if rate_limit := await self._attempt(item, send, ttl, lease):
                await self._pause_webhook(cooldown_key, items, rate_limit.seconds)
                return

    async def _attempt(
        self,
        item: _Digest,
        send: Callable[[str, str], Awaitable[DeliveryOutcome]],
        ttl: int,
        lease: RedisDeliveryLease | None,
    ) -> RateLimited | None:
        outcome: Final = await self._delivery.deliver(
            key=item.receipt, send=partial(send, item.url, item.text), ttl=ttl, lease=lease
        )
        if isinstance(outcome, RateLimited):
            return outcome
        if self._pending.get(item.receipt) is not item:
            return None
        if outcome == "failed":
            delay: Final = random.uniform(1, min(300, 5 << min(item.failures, 6)))
            self._pending[item.receipt] = replace(item, failures=item.failures + 1, due=time.time() + delay)
        elif outcome == "skipped" and not await self._delivery.already_sent(item.receipt):
            self._defer(item, time.time() + 1)
        elif self._pending.get(item.receipt) is item:
            del self._pending[item.receipt]
        return None

    async def _pause_webhook(self, key: str, items: Sequence[_Digest], seconds: int) -> None:
        deadline: Final = await self._record_cooldown(key, seconds)
        for item in items:
            self._defer(item, deadline)

    async def _record_cooldown(self, key: str, seconds: int) -> float:
        deadline: Final = time.time() + seconds
        with service_target("budget_alert_delivery"):
            redis: Final = self._cache.redis_cache
            if redis is not None:
                try:
                    shared: Final = await redis.async_set_max(key, deadline, ttl=seconds)
                except Exception:  # noqa: BLE001  # keep honoring the webhook deadline locally during a Redis outage
                    verbose_proxy_logger.warning("Budget digest rate limit could not be shared")
                else:
                    if shared is not None:
                        await self._cache.async_set_cache(
                            key=key,
                            value=shared,
                            ttl=max(1, math.ceil(shared - time.time())),
                            replace_ttl=True,
                            local_only=True,
                        )
                        return shared
            await self._cache.async_set_cache(key=key, value=deadline, ttl=seconds, replace_ttl=True, local_only=True)
        return deadline

    def _defer(self, item: _Digest, until: float) -> None:
        if self._pending.get(item.receipt) is item:
            self._pending[item.receipt] = replace(item, due=until)
