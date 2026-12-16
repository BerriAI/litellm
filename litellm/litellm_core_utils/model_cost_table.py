"""The live ``litellm.model_cost`` table, every write to it, and its version."""

from __future__ import annotations

import threading
import time
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from itertools import chain
from typing import Final, Generic, ParamSpec, TypeVar

from pydantic import TypeAdapter

from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE

P = ParamSpec("P")
R = TypeVar("R")
Info = TypeVar("Info")


class AliasedCostEntry(dict[str, object]):
    """A ``litellm.model_cost`` row, the one object every alias name of a model is served under."""

    __slots__ = ("based_on", "lineage", "names", "registered_fields")

    def __init__(
        self,
        entry: Mapping[str, object],
        names: tuple[str, ...],
        registered_fields: frozenset[str] = frozenset(),
        lineage: object | None = None,
        based_on: object | None = None,
    ) -> None:
        super().__init__(entry)
        self.names: tuple[str, ...] = names
        self.registered_fields: frozenset[str] = registered_fields
        # A scheduled price switch keeps the lineage of the row it replaces, a registration starts a new one and
        # names the lineage it read in ``based_on``, so a write can tell a switched row from a newer registration
        self.lineage: object = object() if lineage is None else lineage
        self.based_on: object | None = based_on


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
    _apply_scheduled_pricing(table)  # pyright: ignore[reportUnknownArgumentType]  # litellm.model_cost is an untyped dict
    return ModelCostVersion(table=id(table), size=len(table), writes=_WRITES.count)


SCHEDULED_PRICING: Final = "scheduled_pricing"
_SCHEDULE_CHECK_SECONDS: Final = 3600
_NOT_A_PRICE: Final = frozenset({"effective_at", "source"})
_SCHEDULE: Final = TypeAdapter(tuple[Mapping[str, object], ...])


class _ScheduleCheck:
    """The hour and table version ``scheduled_pricing`` was last applied at."""

    __slots__ = ("checked", "listeners", "lock")

    def __init__(self) -> None:
        self.checked: tuple[int, int, int, int] | None = None
        self.listeners: tuple[weakref.WeakMethod[Callable[[], None]], ...] = ()
        self.lock: Final = threading.Lock()


_SCHEDULE_CHECK: Final = _ScheduleCheck()
_ROW_WRITES: Final = threading.Lock()


def when_scheduled_prices_move(drop_cached_prices: Callable[[], None]) -> None:
    """Calls the bound method ``drop_cached_prices`` each time a scheduled price moves, while its owner is alive."""
    with _SCHEDULE_CHECK.lock:
        _SCHEDULE_CHECK.listeners = (*_SCHEDULE_CHECK.listeners, weakref.WeakMethod(drop_cached_prices))


def _is_a_bare_date(written: str) -> bool:
    try:
        date.fromisoformat(written)
    except ValueError:
        return False
    return True


def _effective_at(written: object) -> datetime | None:
    if not isinstance(written, str):
        return None
    try:
        moment: Final = datetime.fromisoformat(written.replace("Z", "+00:00"))
    except ValueError:
        return None
    if _is_a_bare_date(written):
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _due_prices(row: Mapping[str, object], now: datetime) -> Mapping[str, object]:
    """The prices of every ``scheduled_pricing`` entry at or before ``now`` that ``row`` does not carry yet, a later
    entry over an earlier one. ``None`` removes the price. A price ``register_model`` wrote stays unless it
    registered the schedule too."""
    schedule: Final = row.get(SCHEDULED_PRICING)
    if not isinstance(schedule, list):
        return {}
    registered: Final = row.registered_fields if isinstance(row, AliasedCostEntry) else frozenset[str]()
    protected: Final = registered if SCHEDULED_PRICING not in registered else frozenset[str]()
    kept: Final = _NOT_A_PRICE | protected
    entries: Final = _SCHEDULE.validate_python([entry for entry in schedule if isinstance(entry, Mapping)])  # pyright: ignore[reportUnknownVariableType]  # a row is untyped JSON
    dated: Final = tuple((_effective_at(entry.get("effective_at")), entry) for entry in entries)
    due: Final = sorted(
        ((moment, entry) for moment, entry in dated if moment is not None and moment <= now),
        key=lambda pair: pair[0],
    )
    prices: Final = dict(chain.from_iterable(entry.items() for _, entry in due))
    scheduled_prices: Final = {name: value for name, value in prices.items() if name not in kept}
    if not protected or not scheduled_prices:
        return {name: value for name, value in scheduled_prices.items() if _differs(row, name, value)}

    from litellm.utils import without_overridden_price_variants

    overrides: Final = {name: row.get(name) for name in protected}
    updates: Final = without_overridden_price_variants(scheduled_prices, overrides)
    return {name: value for name, value in updates.items() if _differs(row, name, value)}


def _differs(row: Mapping[str, object], name: str, value: object) -> bool:
    return name in row if value is None else row.get(name) != value


def _with_prices(row: Mapping[str, object], prices: Mapping[str, object]) -> Mapping[str, object]:
    fields: Final = {
        name: value for name, value in {**row, **prices}.items() if name not in prices or prices[name] is not None
    }
    return (
        AliasedCostEntry(fields, row.names, row.registered_fields, row.lineage, row.based_on)
        if isinstance(row, AliasedCostEntry)
        else fields
    )


def _apply_scheduled_pricing(table: Mapping[str, object]) -> None:
    """Once per UTC hour and per table write, moves every due ``scheduled_pricing`` price onto its row."""
    seconds: Final = time.time()
    hour: Final = int(seconds // _SCHEDULE_CHECK_SECONDS)
    if _SCHEDULE_CHECK.checked == (hour, id(table), len(table), _WRITES.count):
        return
    with _SCHEDULE_CHECK.lock:
        size: Final = len(table)
        writes: Final = _WRITES.count
        if _SCHEDULE_CHECK.checked == (hour, id(table), size, writes):
            return
        now: Final = datetime.fromtimestamp(seconds, timezone.utc)
        scheduled: Final = {  # pyright: ignore[reportUnknownVariableType]  # a row is untyped JSON
            id(row): row  # pyright: ignore[reportUnknownArgumentType]  # a row is untyped JSON
            for row in tuple(table.values())
            if isinstance(row, dict) and SCHEDULED_PRICING in row
        }
        moved: Final = tuple((row, prices) for row in scheduled.values() if (prices := _due_prices(row, now)))  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # a row is untyped JSON
        switched: Final = {id(row): _with_prices(row, prices) for row, prices in moved}  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # a row is untyped JSON
        if switched and isinstance(table, dict):
            with _ROW_WRITES:
                table.update(  # pyright: ignore[reportUnknownMemberType]  # litellm.model_cost is an untyped dict
                    {
                        key: switched[id(row)]
                        for key, row in tuple(table.items())  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # litellm.model_cost is an untyped dict
                        if scheduled.get(id(row)) is row and id(row) in switched  # pyright: ignore[reportUnknownArgumentType]  # a row is untyped JSON
                    }
                )
        alive: Final = tuple(
            (listener, drop) for listener in _SCHEDULE_CHECK.listeners if (drop := listener()) is not None
        )
        _SCHEDULE_CHECK.listeners = tuple(listener for listener, _ in alive)
        if moved:
            _WRITES.record()
            for _, drop_cached_prices in alive:
                drop_cached_prices()
        # A write that lands during this scan leaves the live version past this one, so the next lookup scans again.
        _SCHEDULE_CHECK.checked = (hour, id(table), size, writes + (1 if moved else 0))


class ScheduleCheckedCache(Generic[P, R, Info]):
    """An ``lru_cache`` outside the table version that applies due ``scheduled_pricing`` before it answers."""

    __slots__ = ("cache_clear", "cache_info", "cached")

    def __init__(self, cached: Callable[P, R], cache_clear: Callable[[], None], cache_info: Callable[[], Info]) -> None:
        self.cached: Final = cached
        self.cache_clear: Final = cache_clear
        self.cache_info: Final = cache_info

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:  # kwargs-ok: forwards a ParamSpec unchanged
        _ = model_cost_version()
        return self.cached(*args, **kwargs)


def publish(table: dict[str, object]) -> None:
    """Makes ``table`` the live ``litellm.model_cost``."""
    import litellm

    litellm.model_cost = table
    _WRITES.record()


def _sharing(rows: Mapping[str, object], key: str, row: object) -> tuple[str, ...]:
    """Every alias of ``row`` that shares the row object ``key`` serves, when a scheduled price switch swapped that
    object in after the registration read the row it replaced."""
    replaced: Final = rows.get(key)
    if (
        not isinstance(row, AliasedCostEntry)
        or not isinstance(replaced, AliasedCostEntry)
        or replaced.lineage is not row.based_on
    ):
        return ()
    return tuple(name for name in row.names if rows.get(name) is replaced)


def _under_every_shared_name(rows: Mapping[str, object], written: Mapping[str, object]) -> Mapping[str, object]:
    return dict(chain.from_iterable(((name, row) for name in _sharing(rows, key, row)) for key, row in written.items()))


def write(rows: dict[str, object], written: Mapping[str, object]) -> None:
    """Writes one registration's rows into ``rows``, the published table."""
    with _ROW_WRITES:
        rows.update({**_under_every_shared_name(rows, written), **written})
    _WRITES.record()


def changed_in_place() -> None:
    """Moves the version and drops the name index after an in-place edit of ``litellm.model_cost``."""
    from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs

    model_cost_inputs.invalidate()
    _WRITES.record()


class VersionCached(Generic[P, R]):
    """Decorates ``function`` with an ``lru_cache`` keyed on the ``litellm.model_cost`` version each call read, and
    exposes that cache's ``cache_clear`` and ``cache_info``."""

    __slots__ = ("_at", "cache_clear", "cache_info")

    def __init__(self, function: Callable[P, R]) -> None:
        def at(
            _version: ModelCostVersion,
            *args: P.args,
            **kwargs: P.kwargs,  # kwargs-ok: forwards a ParamSpec unchanged
        ) -> R:
            return function(*args, **kwargs)

        cached: Final = lru_cache(maxsize=DEFAULT_MAX_LRU_CACHE_SIZE)(at)
        self._at: Final = cached
        self.cache_clear: Final = cached.cache_clear
        self.cache_info: Final = cached.cache_info

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:  # kwargs-ok: forwards a ParamSpec unchanged
        return self._at(model_cost_version(), *args, **kwargs)


@dataclass(frozen=True, slots=True)
class Landing:
    key: str
    base: Mapping[str, object]
    matched_builtin: bool


def published() -> dict[str, object]:
    """The table published as ``litellm.model_cost`` now."""
    import litellm

    return litellm.model_cost
