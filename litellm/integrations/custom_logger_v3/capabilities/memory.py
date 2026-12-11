import math
import time
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Final

from litellm.integrations.custom_logger_v3.capabilities.ops import (
    BackendOp,
    BatchTarget,
    Clock,
    CounterAdjust,
    CounterGetMany,
    CounterIncr,
    CounterReserve,
    KvGet,
    KvGetMany,
    KvSet,
)
from litellm.integrations.custom_logger_v3.capabilities.results import CapabilityFailed, ReserveResult

_WRONG_TYPE: Final = CapabilityFailed(reason="key holds a value of another type")


@dataclass(frozen=True, slots=True)
class _Entry:
    value: int | str
    expires_at: float | None


class InMemoryStore:
    """Process-local store for counters and kv. Each ``execute`` applies its ops in queue order without awaiting,
    so a flush is atomic with respect to every other coroutine on the loop."""

    __slots__ = ("_clock", "_entries")

    def __init__(self, clock: Clock = time.time) -> None:
        self._clock: Final = clock
        self._entries: Final[dict[str, _Entry]] = {}  # mutable-ok: the store is the backend's state

    @property
    def batch_identity(self) -> Hashable:
        return id(self)

    async def execute(self, ops: tuple[BackendOp, ...]) -> None:
        now: Final = self._clock()
        for op in ops:
            self._apply(op, now)

    def _live(self, key: str, now: float) -> _Entry | None:
        entry: Final = self._entries.get(key)
        if entry is None or (entry.expires_at is not None and entry.expires_at <= now):
            return None
        return entry

    def _int(self, key: str, now: float) -> int | None | CapabilityFailed:
        entry: Final = self._live(key, now)
        if entry is None:
            return None
        return entry.value if isinstance(entry.value, int) else _WRONG_TYPE

    def _str(self, key: str, now: float) -> str | None | CapabilityFailed:
        entry: Final = self._live(key, now)
        if entry is None:
            return None
        return entry.value if isinstance(entry.value, str) else _WRONG_TYPE

    def _add(self, key: str, delta: int, ttl_s: int | None, now: float) -> int | CapabilityFailed:
        current: Final = self._int(key, now)
        if isinstance(current, CapabilityFailed):
            return current
        entry: Final = self._live(key, now)
        kept_expiry: Final = entry.expires_at if entry is not None else None
        expires_at: Final = kept_expiry if kept_expiry is not None or ttl_s is None else now + ttl_s
        value: Final = (current or 0) + delta
        self._entries[key] = _Entry(value=value, expires_at=expires_at)
        return value

    def _reserve(self, op: CounterReserve, now: float) -> ReserveResult | CapabilityFailed:
        current: Final = self._int(op.key, now)
        previous: Final = self._int(op.previous_key, now) if op.previous_key is not None else None
        if isinstance(current, CapabilityFailed):
            return current
        if isinstance(previous, CapabilityFailed):
            return previous
        before: Final = (current or 0) + math.ceil((previous or 0) * op.previous_weight)
        if before + op.amount > op.limit:
            return ReserveResult(allowed=False, current=before, limit=op.limit, reservation=None)
        added: Final = self._add(op.key, op.amount, op.ttl_s, now)
        if isinstance(added, CapabilityFailed):
            return added
        return ReserveResult(allowed=True, current=before + op.amount, limit=op.limit, reservation=op.reservation())

    def _apply(self, op: BackendOp, now: float) -> None:
        match op:
            case CounterIncr():
                op.result.resolve(self._add(op.key, op.amount, op.ttl_s, now))
            case CounterAdjust():
                op.result.resolve(self._add(op.key, op.delta, None, now))
            case CounterGetMany():
                values: Final = tuple(self._int(key, now) for key in op.keys)
                failure: Final = next((value for value in values if isinstance(value, CapabilityFailed)), None)
                op.result.resolve(
                    failure
                    if failure is not None
                    else tuple(value for value in values if not isinstance(value, CapabilityFailed))
                )
            case CounterReserve():
                reserved: Final = self._reserve(op, now)
                if not op.result.resolve(reserved) and isinstance(reserved, ReserveResult) and reserved.allowed:
                    self._add(op.key, -op.amount, None, now)
            case KvGet():
                op.result.resolve(self._str(op.key, now))
            case KvSet():
                self._entries[op.key] = _Entry(value=op.value, expires_at=None if op.ttl_s is None else now + op.ttl_s)
                op.result.resolve(None)
            case KvGetMany():
                texts: Final = tuple(self._str(key, now) for key in op.keys)
                text_failure: Final = next((text for text in texts if isinstance(text, CapabilityFailed)), None)
                op.result.resolve(
                    text_failure
                    if text_failure is not None
                    else tuple(text for text in texts if not isinstance(text, CapabilityFailed))
                )


@dataclass(frozen=True, slots=True)
class InMemoryCounterBackend:
    store: InMemoryStore = field(default_factory=InMemoryStore)

    @property
    def target(self) -> BatchTarget:
        return self.store


@dataclass(frozen=True, slots=True)
class InMemoryKvBackend:
    store: InMemoryStore = field(default_factory=InMemoryStore)

    @property
    def target(self) -> BatchTarget:
        return self.store
