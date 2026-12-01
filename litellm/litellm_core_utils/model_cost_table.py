"""The live ``litellm.model_cost`` table, every write to it, and its version."""

from __future__ import annotations

import time
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from itertools import chain
from typing import Final, Generic, ParamSpec, TypeVar

from litellm._internal_context import current_billing_time
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE, FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS
from litellm.rust_bridge._native import scheduled_prices, scheduled_switches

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
    current: Final = _SWITCHES.version == model_cost_version()
    rows.update(written)
    _WRITES.record()
    if current:
        _SWITCHES.add(written.values(), model_cost_version())


class _Switches:
    """Every moment a ``scheduled_pricing`` entry of the published table changes a price, oldest first. A moment a
    row no longer has may stay listed, which only prices a row again that did not change."""

    __slots__ = ("moments", "version")

    def __init__(self) -> None:
        self.version: ModelCostVersion | None = None
        self.moments: tuple[datetime, ...] = ()

    def add(self, rows: Iterable[object], version: ModelCostVersion) -> None:
        added: Final = _switches_of(rows)
        self.moments = tuple(sorted({*self.moments, *added})) if added else self.moments
        self.version = version

    def read(self) -> tuple[datetime, ...]:
        version: Final = model_cost_version()
        if self.version != version:
            self.moments = tuple(sorted(set(_switches_of(published().values()))))
            self.version = version
        return self.moments


def _switches_of(rows: Iterable[object]) -> tuple[datetime, ...]:
    scheduled: Final = (row for row in rows if isinstance(row, Mapping) and SCHEDULED_PRICING in row)  # pyright: ignore[reportUnknownVariableType]  # an untyped cost map row
    return tuple(
        chain.from_iterable(
            scheduled_switches(row[SCHEDULED_PRICING])  # pyright: ignore[reportUnknownArgumentType]  # an untyped cost map row
            for row in scheduled  # pyright: ignore[reportUnknownVariableType]  # an untyped cost map row
        )
    )


_SWITCHES: Final = _Switches()


def pricing_epoch() -> int:
    """How many scheduled price changes of the published table are in effect at the current billing time. Anything
    derived from a row's prices is cached under it beside the table version, so it is read again at each switch."""
    moments: Final = _SWITCHES.read()
    return bisect_right(moments, current_billing_time()) if moments else 0


@dataclass(frozen=True, slots=True)
class _Priced:
    written: Mapping[str, object]
    version: ModelCostVersion
    since: datetime | None
    until: datetime | None
    row: Mapping[str, object]

    def holds(self, written: Mapping[str, object], version: ModelCostVersion, at: datetime) -> bool:
        return (
            self.written is written
            and self.version == version
            and (self.since is None or self.since <= at)
            and (self.until is None or at < self.until)
        )


_PRICED: Final = OrderedDict[int, _Priced]()

RowT = TypeVar("RowT", bound=Mapping[str, object] | None)


def priced_now(row: RowT) -> RowT:
    """``row`` as it prices at the current billing time: each ``scheduled_pricing`` entry in effect replaces the
    prices it names, oldest first. A price ``register_model`` wrote stays unless it registered the schedule too.
    A row with no schedule is returned as is, and a row with one is kept until its next switch."""
    if row is None or SCHEDULED_PRICING not in row:
        return row
    at: Final = current_billing_time()
    version: Final = model_cost_version()
    kept: Final = _PRICED.get(id(row))
    if kept is not None and kept.holds(row, version, at):
        return kept.row  # pyright: ignore[reportReturnType]  # the row kept for this very object
    changes, since, until = scheduled_prices(row[SCHEDULED_PRICING], at)
    registered: Final = row.registered_fields if isinstance(row, AliasedCostEntry) else frozenset[str]()
    applied: Final = {
        key: value for key, value in changes.items() if SCHEDULED_PRICING in registered or key not in registered
    }
    removed: Final = frozenset(key for key, value in applied.items() if value is None)
    merged: Final = {key: value for key, value in {**row, **applied}.items() if key not in removed}
    priced: Final = AliasedCostEntry(merged, row.names, registered) if isinstance(row, AliasedCostEntry) else merged
    _PRICED.pop(id(row), None)
    _PRICED[id(row)] = _Priced(row, version, since, until, priced)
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


class VersionCached(Generic[P, R]):
    """Decorates ``function`` with an ``lru_cache`` keyed on the ``litellm.model_cost`` version each call read, and
    exposes that cache's ``cache_clear`` and ``cache_info``. A result ``function`` wraps in ``FailedLookup`` is returned
    unwrapped and kept for ``FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS`` after the call that failed returned."""

    __slots__ = ("_call", "cache_clear", "cache_info")

    def __init__(self, function: Callable[P, R | FailedLookup[R]]) -> None:
        class Failed(Exception):
            def __init__(self, value: R) -> None:
                super().__init__()
                self.value: Final = value

        def at(
            _version: ModelCostVersion,
            _pricing_epoch: int,
            *args: P.args,
            **kwargs: P.kwargs,  # kwargs-ok: forwards a ParamSpec unchanged
        ) -> R:
            result: Final = function(*args, **kwargs)
            if isinstance(result, FailedLookup):
                raise Failed(result.value)
            return result

        lasting: Final = lru_cache(maxsize=DEFAULT_MAX_LRU_CACHE_SIZE)(at)
        failures: Final = OrderedDict[Hashable, _Failure[R]]()

        def call(*args: P.args, **kwargs: P.kwargs) -> R:  # kwargs-ok: forwards a ParamSpec unchanged
            version: Final = model_cost_version()
            key: Final = (version, pricing_epoch(), args, tuple(sorted(kwargs.items())))
            recent: Final = failures.get(key)
            if recent is not None and time.monotonic() - recent.failed_at < FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS:
                return recent.value
            try:
                return lasting(version, key[1], *args, **kwargs)
            except Failed as failed:
                failures.pop(key, None)
                failures[key] = _Failure(failed.value, time.monotonic())
                if len(failures) > DEFAULT_MAX_LRU_CACHE_SIZE:
                    failures.popitem(last=False)
                return failed.value

        def cache_clear() -> None:
            lasting.cache_clear()
            failures.clear()

        self._call: Final = call
        self.cache_clear: Final = cache_clear
        self.cache_info: Final = lasting.cache_info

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
