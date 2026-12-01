"""The live ``litellm.model_cost`` table, every write to it, and its version."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from typing import Final, Generic, NamedTuple, ParamSpec, TypeVar

from litellm._internal_context import current_billing_time
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE, FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS
from litellm.rust_bridge._rust import scheduled_prices

SCHEDULED_PRICING: Final = "scheduled_pricing"

P = ParamSpec("P")
R = TypeVar("R")


class AliasedCostEntry(dict[str, object]):
    """A ``litellm.model_cost`` row, the one object every alias name of a model is served under."""

    __slots__ = ("names", "registered_fields")

    def __init__(
        self, entry: Mapping[str, object], names: tuple[str, ...], registered_fields: frozenset[str] = frozenset()
    ) -> None:
        super().__init__(entry)
        self.names: tuple[str, ...] = names
        self.registered_fields: frozenset[str] = registered_fields


@dataclass(frozen=True, slots=True)
class ModelCostVersion:
    table: int
    size: int
    writes: int


class _Writes:
    __slots__ = ("count",)

    def __init__(self) -> None:
        self.count: int = 0

    def record(self) -> None:
        self.count += 1


_WRITES: Final = _Writes()


def model_cost_version() -> ModelCostVersion:
    import litellm

    table: Final = litellm.model_cost
    return ModelCostVersion(table=id(table), size=len(table), writes=_WRITES.count)


def publish(table: dict[str, object]) -> None:
    """Makes ``table`` the live ``litellm.model_cost``."""
    import litellm

    litellm.model_cost = table
    _WRITES.record()


def write(rows: dict[str, object], written: Mapping[str, object]) -> None:
    """Writes one registration's rows into ``rows``, the published table."""
    rows.update(written)
    _WRITES.record()


SCHEDULED_PRICE_SECONDS: Final = 3600


def pricing_epoch() -> int:
    """The ``SCHEDULED_PRICE_SECONDS`` window the current billing time falls in. Anything derived from a row with
    ``scheduled_pricing`` is kept for the window it was read in, so it is read again at most that long after an
    entry takes effect, and on the entry's moment when that is a whole hour in UTC."""
    return int(current_billing_time().timestamp() // SCHEDULED_PRICE_SECONDS)


class _ScheduledReads:
    """Counts reads of rows with ``scheduled_pricing``, so ``VersionCached`` can tell which results came from one."""

    __slots__ = ("count",)

    def __init__(self) -> None:
        self.count: int = 0

    def record(self) -> None:
        self.count += 1


_SCHEDULED_READS: Final = _ScheduledReads()


@dataclass(frozen=True, slots=True)
class _Priced:
    written: Mapping[str, object]
    version: ModelCostVersion
    epoch: int
    row: Mapping[str, object]

    def holds(self, written: Mapping[str, object], version: ModelCostVersion, epoch: int) -> bool:
        return self.written is written and self.version == version and self.epoch == epoch


_PRICED: Final = OrderedDict[int, _Priced]()

RowT = TypeVar("RowT", bound=Mapping[str, object] | None)


def priced_now(row: RowT) -> RowT:
    """``row`` as it prices at the current billing time: each ``scheduled_pricing`` entry in effect replaces the
    prices it names, oldest first. A price ``register_model`` wrote stays unless it registered the schedule too.
    A row with no schedule is returned as is, and a row with one is kept for the ``pricing_epoch`` it was read in."""
    if row is None or SCHEDULED_PRICING not in row:
        return row
    _SCHEDULED_READS.record()
    version: Final = model_cost_version()
    epoch: Final = pricing_epoch()
    kept: Final = _PRICED.get(id(row))
    if kept is not None and kept.holds(row, version, epoch):
        return kept.row  # pyright: ignore[reportReturnType]  # the row kept for this very object
    changes: Final = scheduled_prices(row[SCHEDULED_PRICING], current_billing_time())
    registered: Final = row.registered_fields if isinstance(row, AliasedCostEntry) else frozenset[str]()
    applied: Final = {
        key: value for key, value in changes.items() if SCHEDULED_PRICING in registered or key not in registered
    }
    removed: Final = frozenset(key for key, value in applied.items() if value is None)
    merged: Final = {key: value for key, value in {**row, **applied}.items() if key not in removed}
    priced: Final = AliasedCostEntry(merged, row.names, registered) if isinstance(row, AliasedCostEntry) else merged
    _PRICED.pop(id(row), None)
    _PRICED[id(row)] = _Priced(row, version, epoch, priced)
    if len(_PRICED) > DEFAULT_MAX_LRU_CACHE_SIZE:
        _PRICED.popitem(last=False)
    return priced  # pyright: ignore[reportReturnType]  # a copy of the row with the same type


def changed_in_place() -> None:
    """Moves the version and drops the name index after an in-place edit of ``litellm.model_cost``."""
    from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs

    model_cost_inputs.invalidate()
    _WRITES.record()


@dataclass(frozen=True, slots=True)
class FailedLookup(Generic[R]):
    """The default a failed lookup answered with, which ``VersionCached`` keeps for
    ``FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS`` after the failure, so the lookup is sent again at most that often."""

    value: R


@dataclass(frozen=True, slots=True)
class _Failure(Generic[R]):
    value: R
    failed_at: float


@dataclass(frozen=True, slots=True)
class _Kept(Generic[R]):
    value: R
    epoch: int | None


class _Hits:
    __slots__ = ("hits", "misses")

    def __init__(self) -> None:
        self.hits: int = 0
        self.misses: int = 0


class CacheInfo(NamedTuple):
    hits: int
    misses: int
    maxsize: int
    currsize: int


class VersionCached(Generic[P, R]):
    """Keeps each result of ``function`` under the ``litellm.model_cost`` version the call read, and exposes
    ``cache_clear`` and ``cache_info``. A result that read a row with ``scheduled_pricing`` is kept only for the
    ``pricing_epoch`` it was computed in. A result ``function`` wraps in ``FailedLookup`` is returned unwrapped and
    kept for ``FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS`` after the call that failed returned."""

    __slots__ = ("_call", "cache_clear", "cache_info")

    def __init__(self, function: Callable[P, R | FailedLookup[R]]) -> None:
        lasting: Final = OrderedDict[Hashable, _Kept[R]]()  # mutable-ok: the cache itself, changed under ``lock``
        failures: Final = OrderedDict[Hashable, _Failure[R]]()  # mutable-ok: the cache itself, changed under ``lock``
        counts: Final = _Hits()
        lock: Final = threading.Lock()

        def kept_value(key: Hashable) -> _Kept[R] | None:
            with lock:
                kept: Final = lasting.get(key)
                if kept is not None and (kept.epoch is None or kept.epoch == pricing_epoch()):
                    counts.hits += 1
                    lasting.move_to_end(key)
                    return kept
                recent: Final = failures.get(key)
                if recent is not None and time.monotonic() - recent.failed_at < FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS:
                    return _Kept(recent.value, None)
                counts.misses += 1
                return None

        def call(*args: P.args, **kwargs: P.kwargs) -> R:  # kwargs-ok: forwards a ParamSpec unchanged
            key: Final = (model_cost_version(), args, tuple(sorted(kwargs.items())))
            kept: Final = kept_value(key)
            if kept is not None:
                if kept.epoch is not None:
                    _SCHEDULED_READS.record()
                return kept.value
            epoch: Final = pricing_epoch()
            reads_before: Final = _SCHEDULED_READS.count
            result: Final = function(*args, **kwargs)
            if isinstance(result, FailedLookup):
                failure: Final[_Failure[R]] = _Failure(result.value, time.monotonic())  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # isinstance loses the FailedLookup parameter
                with lock:
                    failures.pop(key, None)
                    failures[key] = failure
                    if len(failures) > DEFAULT_MAX_LRU_CACHE_SIZE:
                        failures.popitem(last=False)
                return failure.value
            scheduled: Final = _SCHEDULED_READS.count != reads_before
            with lock:
                lasting.pop(key, None)
                lasting[key] = _Kept(result, epoch if scheduled else None)
                if len(lasting) > DEFAULT_MAX_LRU_CACHE_SIZE:
                    lasting.popitem(last=False)
            return result

        def cache_clear() -> None:
            with lock:
                lasting.clear()
                failures.clear()
                counts.hits = counts.misses = 0

        def cache_info() -> CacheInfo:
            with lock:
                return CacheInfo(counts.hits, counts.misses, DEFAULT_MAX_LRU_CACHE_SIZE, len(lasting))

        self._call: Final = call
        self.cache_clear: Final = cache_clear
        self.cache_info: Final = cache_info

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:  # kwargs-ok: forwards a ParamSpec unchanged
        return self._call(*args, **kwargs)


@dataclass(frozen=True, slots=True)
class Landing:
    key: str
    base: Mapping[str, object]
    matched_builtin: bool


def published() -> dict[str, object]:
    """The table published as ``litellm.model_cost`` now."""
    import litellm

    return litellm.model_cost
