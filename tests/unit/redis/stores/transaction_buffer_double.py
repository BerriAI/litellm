from __future__ import annotations

from collections.abc import Sequence

from litellm.rust_bridge._rust import RedisStoreError


class MemoryTransactionBuffer:
    """A ``TransactionBufferHandle`` over lists in this process. ``down`` fails every call as Redis being
    unreachable does."""

    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}
        self.receipts: set[tuple[str, str]] = set()
        self.down = False
        self.ttls: dict[str, int] = {}

    def _check_up(self) -> None:
        if self.down:
            raise RedisStoreError("transport", "redis unreachable")

    async def push(self, queue: str, values: Sequence[str]) -> int:
        self._check_up()
        stored = self.lists.setdefault(queue, [])
        stored.extend(values)
        return len(stored)

    async def push_trimmed(self, queue: str, values: Sequence[str], max_len: int, ttl: int = 0) -> int:
        pushed_len = await self.push(queue, values)
        if max_len > 0:
            del self.lists[queue][:-max_len]
        if ttl > 0:
            self.ttls[queue] = ttl
        return pushed_len

    async def push_all(
        self, entries: Sequence[tuple[str, Sequence[str]]], max_len: int = 0, ttl: int = 0
    ) -> Sequence[int]:
        return [await self.push_trimmed(queue, values, max_len, ttl) for queue, values in entries]

    async def lengths(self, queues: Sequence[str]) -> Sequence[int]:
        self._check_up()
        return tuple(len(self.lists.get(queue, ())) for queue in queues)

    async def publish_legacy(
        self, delivery: str, entries: Sequence[tuple[str, str]], max_len: int = 10_000, ttl: int = 86_400
    ) -> Sequence[int]:
        self._check_up()
        queues = list(dict.fromkeys(queue for queue, _ in entries))
        lengths = []
        for queue in queues:
            if (queue, delivery) in self.receipts:
                lengths.append(len(self.lists.get(queue, ())))
                continue
            lengths.append(
                await self.push_trimmed(queue, tuple(value for held, value in entries if held == queue), max_len, ttl)
            )
            self.receipts.add((queue, delivery))
        return lengths

    async def pop(self, queue: str, count: int) -> Sequence[str]:
        self._check_up()
        stored = self.lists.get(queue, [])
        popped = stored[:count]
        del stored[:count]
        return popped

    async def pop_all(self, takes: Sequence[tuple[str, int]]) -> Sequence[Sequence[str]]:
        return [await self.pop(queue, count) for queue, count in takes]
