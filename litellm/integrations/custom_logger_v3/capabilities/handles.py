import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias, TypeVar

from litellm.integrations.custom_logger_v3.capabilities.ledger import CapabilityRef, OpQueue
from litellm.integrations.custom_logger_v3.capabilities.ops import (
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
from litellm.integrations.custom_logger_v3.capabilities.results import (
    CapabilityFailed,
    Pending,
    Reservation,
    ReserveResult,
    WindowInfo,
)

_T = TypeVar("_T")

NOT_IMPLEMENTED: Final = CapabilityFailed(reason="not implemented in the draft")


def _failed_op(queue: OpQueue, ref: CapabilityRef, failure: CapabilityFailed) -> Pending[_T]:
    pending: Final[Pending[_T]] = Pending()
    pending.fail(failure)
    queue.add_resolved(ref, pending)
    return pending


@dataclass(frozen=True, slots=True)
class CountersHandle:
    ref: CapabilityRef
    target: BatchTarget
    queue: OpQueue
    clock: Clock

    def incr(self, key: str, amount: int = 1, ttl_s: int | None = None) -> Pending[int]:
        result: Final[Pending[int]] = Pending()
        self.queue.add(self.ref, self.target, CounterIncr(self.ref.key(key), amount, ttl_s, result))
        return result

    def get_many(self, keys: Sequence[str]) -> Pending[tuple[int | None, ...]]:
        result: Final[Pending[tuple[int | None, ...]]] = Pending()
        prefixed: Final = tuple(self.ref.key(key) for key in keys)
        self.queue.add(self.ref, self.target, CounterGetMany(prefixed, result))
        return result

    def reserve(self, key: str, amount: int, limit: int, ttl_s: int | None = None) -> Pending[ReserveResult]:
        result: Final[Pending[ReserveResult]] = Pending()
        op: Final = CounterReserve(
            callback=self.ref.callback,
            capability=self.ref.name,
            key=self.ref.key(key),
            amount=amount,
            limit=limit,
            ttl_s=ttl_s,
            window=None,
            previous_key=None,
            previous_overlap_s=0.0,
            result=result,
        )
        self.queue.add(self.ref, self.target, op)
        return result

    def check_and_reserve(self, key: str, amount: int, limit: int, window_s: int) -> Pending[ReserveResult]:
        """Sliding window: the current fixed window's count plus the previous window's count weighted by the share
        of it the sliding window still covers."""
        if window_s <= 0:
            return _failed_op(self.queue, self.ref, CapabilityFailed(reason="window_s must be positive"))
        now: Final = self.clock()
        index: Final = math.floor(now / window_s)
        result: Final[Pending[ReserveResult]] = Pending()
        op: Final = CounterReserve(
            callback=self.ref.callback,
            capability=self.ref.name,
            key=self.ref.window_key(key, window_s, index),
            amount=amount,
            limit=limit,
            ttl_s=2 * window_s,
            window=WindowInfo(window_s=window_s, index=index),
            previous_key=self.ref.window_key(key, window_s, index - 1),
            previous_overlap_s=(index + 1) * window_s - now,
            result=result,
        )
        self.queue.add(self.ref, self.target, op)
        return result

    def settle(self, reservation: Reservation, actual: int) -> Pending[int]:
        if (reservation.callback, reservation.capability) != (self.ref.callback, self.ref.name):
            return _failed_op(
                self.queue, self.ref, CapabilityFailed(reason="reservation belongs to another capability")
            )
        result: Final[Pending[int]] = Pending()
        self.queue.add(self.ref, self.target, CounterAdjust(reservation.key, actual - reservation.amount, result))
        return result


@dataclass(frozen=True, slots=True)
class KvHandle:
    ref: CapabilityRef
    target: BatchTarget
    queue: OpQueue

    def get(self, key: str) -> Pending[str | None]:
        result: Final[Pending[str | None]] = Pending()
        self.queue.add(self.ref, self.target, KvGet(self.ref.key(key), result))
        return result

    def set(self, key: str, value: str, ttl_s: int | None = None) -> Pending[None]:
        result: Final[Pending[None]] = Pending()
        self.queue.add(self.ref, self.target, KvSet(self.ref.key(key), value, ttl_s, result))
        return result

    def get_many(self, keys: Sequence[str]) -> Pending[tuple[str | None, ...]]:
        result: Final[Pending[tuple[str | None, ...]]] = Pending()
        prefixed: Final = tuple(self.ref.key(key) for key in keys)
        self.queue.add(self.ref, self.target, KvGetMany(prefixed, result))
        return result


@dataclass(frozen=True, slots=True)
class LookupHandle:
    ref: CapabilityRef
    queue: OpQueue

    def get(self, key: str) -> Pending[str | None]:
        return _failed_op(self.queue, self.ref, NOT_IMPLEMENTED)


@dataclass(frozen=True, slots=True)
class SinkHandle:
    ref: CapabilityRef
    queue: OpQueue

    def emit(self, payload: str) -> Pending[None]:
        return _failed_op(self.queue, self.ref, NOT_IMPLEMENTED)


@dataclass(frozen=True, slots=True)
class HttpHandle:
    ref: CapabilityRef
    queue: OpQueue

    def request(self, method: str, url: str, body: str | None = None) -> Pending[str]:
        return _failed_op(self.queue, self.ref, NOT_IMPLEMENTED)


@dataclass(frozen=True, slots=True)
class SecretsHandle:
    ref: CapabilityRef
    queue: OpQueue

    def get(self, name: str) -> Pending[str]:
        return _failed_op(self.queue, self.ref, NOT_IMPLEMENTED)


CapabilityHandle: TypeAlias = CountersHandle | KvHandle | LookupHandle | SinkHandle | HttpHandle | SecretsHandle
