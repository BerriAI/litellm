import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Final

from litellm.repositories.accounting_delivery_repository import DeliveryBacklog, DeliveryStorage

if TYPE_CHECKING:
    from prometheus_client import Counter as PrometheusCounter
    from prometheus_client import Gauge, Histogram


@dataclass(frozen=True, slots=True)
class _Instruments:
    pending: "Gauge"
    parked: "Gauge"
    oldest: "Gauge"
    batch_time: "Histogram"
    batch_count: "Gauge"
    table_bytes: "Gauge"
    deferred: "PrometheusCounter"


@cache
def _instruments() -> _Instruments | None:
    try:
        # prometheus-client ships only in the proxy-runtime extra, so a plain litellm[proxy] install lands here
        from prometheus_client import Counter, Gauge, Histogram
    except ImportError:
        return None
    return _Instruments(
        pending=Gauge("litellm_accounting_pending", "Pending SpendLogs deliveries", multiprocess_mode="livemax"),
        parked=Gauge("litellm_accounting_parked", "Parked SpendLogs deliveries", multiprocess_mode="livemax"),
        oldest=Gauge(
            "litellm_accounting_oldest_pending_seconds",
            "Age of the oldest pending SpendLogs delivery",
            multiprocess_mode="livemax",
        ),
        batch_time=Histogram("litellm_accounting_batch_seconds", "SpendLogs delivery worker batch time"),
        batch_count=Gauge(
            "litellm_accounting_batch_deliveries", "Retained batch deliveries", multiprocess_mode="livemax"
        ),
        table_bytes=Gauge(
            "litellm_accounting_delivery_table_bytes", "Delivery table size in bytes", multiprocess_mode="livemax"
        ),
        deferred=Counter(
            "litellm_accounting_deferred_deliveries",
            "SpendLogs deliveries left for a later flush, counted again each time a delivery is left",
        ),
    )


def record_backlog(backlog: DeliveryBacklog, seconds: float) -> None:
    instruments: Final = _instruments()
    if instruments is None:
        return
    instruments.pending.set(backlog.pending_count)
    instruments.parked.set(backlog.parked_count)
    instruments.oldest.set(max(0.0, backlog.oldest_pending_seconds))
    instruments.batch_time.observe(seconds)


def record_deferred(count: int) -> None:
    instruments: Final = _instruments()
    if instruments is None:
        return
    instruments.deferred.inc(count)


def record_storage(storage: DeliveryStorage) -> None:
    instruments: Final = _instruments()
    if instruments is None:
        return
    instruments.batch_count.set(storage.batch_count)
    instruments.table_bytes.set(storage.table_bytes)


class Cadence:
    __slots__ = ("_clock", "_last")

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._last: float | None = None

    def due(self, interval_seconds: float) -> bool:
        now: Final = self._clock()
        if self._last is not None and now - self._last < interval_seconds:
            return False
        self._last = now
        return True


class DrainPace:
    """Tells a drain leader that keeps falling behind to give the lease up and sit one flush out, so a pod that
    drains faster, such as one nearer the database, can take it."""

    __slots__ = ("_behind", "_pending", "_sitting_out")

    def __init__(self) -> None:
        self._behind = 0
        self._pending = 0
        self._sitting_out = False

    def sits_out(self) -> bool:
        sitting_out: Final = self._sitting_out
        self._sitting_out = False
        return sitting_out

    def kept_up(self) -> None:
        self._behind = 0
        self._pending = 0

    def fell_behind(self, pending: int, *, limit: int = 3) -> bool:
        """Whether this is the ``limit``th flush in a row that left a larger backlog than the one before it."""
        self._behind = self._behind + 1 if pending > self._pending else 0
        self._pending = pending
        if self._behind < limit:
            return False
        self.kept_up()
        self._sitting_out = True
        return True
