from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from litellm.redis.stores.transaction_buffer.handle import TransactionBufferHandle

__all__ = ["TransactionBufferStore"]


class TransactionBufferStore:
    """The Redis lists a pod parks its pending database writes in until the pod holding the writer lock drains
    them. A queue is one of the ``REDIS_*_BUFFER_KEY`` constants. Every method raises ``RedisStoreError`` when
    Redis fails it."""

    def __init__(self, handle: TransactionBufferHandle) -> None:
        self._handle: Final = handle

    async def push(self, queue: str, values: Sequence[str]) -> int:
        """Appends ``values`` and returns the queue's length."""
        return await self._handle.push(queue, tuple(values))

    async def push_trimmed(self, queue: str, values: Sequence[str], max_len: int, ttl: int = 0) -> int:
        """Appends ``values`` and keeps the newest ``max_len`` in one transaction. Returns the length before the
        trim, so the caller can tell how many of the oldest it dropped."""
        return await self._handle.push_trimmed(queue, tuple(values), max(0, max_len), max(0, ttl))

    async def push_all(
        self, entries: Sequence[tuple[str, Sequence[str]]], max_len: int = 0, ttl: int = 0
    ) -> Sequence[int]:
        """Appends each queue's values in one round trip and returns each queue's length, in the order given."""
        if not entries:
            return ()
        return await self._handle.push_all(
            tuple((queue, tuple(values)) for queue, values in entries), max(0, max_len), max(0, ttl)
        )

    async def lengths(self, queues: Sequence[str]) -> Sequence[int]:
        return await self._handle.lengths(tuple(queues)) if queues else ()

    async def pop(self, queue: str, count: int) -> Sequence[str]:
        """Takes up to ``count`` of the oldest values out of the queue. Empty when the queue is."""
        return await self._handle.pop(queue, count)

    async def pop_all(self, takes: Sequence[tuple[str, int]]) -> Sequence[Sequence[str]]:
        """Takes up to each queue's count of its oldest values in one round trip, in the order given. A queue
        whose pop failed reads as empty when another queue gave up values."""
        if not takes:
            return ()
        return await self._handle.pop_all(tuple(takes))
