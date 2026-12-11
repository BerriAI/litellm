import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Protocol, TypeAlias

from litellm.integrations.custom_logger_v3.capabilities.results import Pending, Reservation, ReserveResult, WindowInfo

Clock: TypeAlias = Callable[[], float]


@dataclass(frozen=True, slots=True)
class CounterIncr:
    key: str
    amount: int
    ttl_s: int | None
    result: Pending[int]


@dataclass(frozen=True, slots=True)
class CounterGetMany:
    keys: tuple[str, ...]
    result: Pending[tuple[int | None, ...]]


@dataclass(frozen=True, slots=True)
class CounterReserve:
    """A reservation of ``amount`` against ``limit``. For a sliding window the estimate is the current bucket plus the
    previous bucket scaled by the seconds of it the sliding window still overlaps."""

    callback: str
    capability: str
    key: str
    amount: int
    limit: int
    ttl_s: int | None
    window: WindowInfo | None
    previous_key: str | None
    previous_overlap_s: float
    result: Pending[ReserveResult]

    def previous_share(self, previous: int) -> int:
        if self.window is None:
            return 0
        return math.ceil(previous * self.previous_overlap_s / self.window.window_s)

    def reservation(self) -> Reservation:
        return Reservation(
            callback=self.callback, capability=self.capability, key=self.key, amount=self.amount, window=self.window
        )


@dataclass(frozen=True, slots=True)
class CounterAdjust:
    key: str
    delta: int
    result: Pending[int]


@dataclass(frozen=True, slots=True)
class KvGet:
    key: str
    result: Pending[str | None]


@dataclass(frozen=True, slots=True)
class KvSet:
    key: str
    value: str
    ttl_s: int | None
    result: Pending[None]


@dataclass(frozen=True, slots=True)
class KvGetMany:
    keys: tuple[str, ...]
    result: Pending[tuple[str | None, ...]]


BackendOp: TypeAlias = CounterIncr | CounterGetMany | CounterReserve | CounterAdjust | KvGet | KvSet | KvGetMany


class BatchTarget(Protocol):
    """One backend client. Every op routed to targets with the same ``batch_identity`` in a flush goes out as one
    ``execute`` call, which resolves each op's ``result``."""

    @property
    def batch_identity(self) -> Hashable: ...

    async def execute(self, ops: tuple[BackendOp, ...]) -> None: ...


class CounterBackend(Protocol):
    @property
    def target(self) -> BatchTarget: ...


class KvBackend(Protocol):
    @property
    def target(self) -> BatchTarget: ...


@dataclass(frozen=True, slots=True)
class CapabilityBackends:
    counters: CounterBackend
    kv: KvBackend
