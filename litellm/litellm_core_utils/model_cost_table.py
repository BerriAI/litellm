"""The live ``litellm.model_cost`` table, every write to it, and its version."""

from __future__ import annotations

import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Generator, Hashable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from itertools import chain
from typing import Final, Generic, ParamSpec, TypeVar

from pydantic import TypeAdapter

from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE, FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS

P = ParamSpec("P")
R = TypeVar("R")
Info = TypeVar("Info")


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
    __slots__ = ("count", "scheduled")

    def __init__(self) -> None:
        self.count: int = 0
        self.scheduled: int = 0

    def record(self, *, affects_scheduled_pricing: bool = True) -> None:
        self.count += 1
        if affects_scheduled_pricing:
            self.scheduled += 1


_WRITES: Final = _Writes()
_REPLAY_TABLE: Final[ContextVar[int | None]] = ContextVar("_REPLAY_TABLE", default=None)


@contextmanager
def replaying_deployments() -> Generator[None]:
    """Skip redundant schedule scans for ordinary writes to the table being replayed."""
    rows: Final = published()
    token: Final = _REPLAY_TABLE.set(id(rows))
    try:
        yield
    finally:
        _REPLAY_TABLE.reset(token)


def model_cost_version() -> ModelCostVersion:
    import litellm

    table: Final = litellm.model_cost
    _apply_scheduled_pricing(table)  # pyright: ignore[reportUnknownArgumentType]  # litellm.model_cost is an untyped dict
    return ModelCostVersion(table=id(table), size=len(table), writes=_WRITES.count)


SCHEDULED_PRICING: Final = "scheduled_pricing"
_SCHEDULE_CHECK_SECONDS: Final = 3600
_NOT_A_PRICE: Final = frozenset({"effective_at", "source"})
_SCHEDULE: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_RATE_BLOCK: Final = TypeAdapter(Mapping[object, object])
_TIER_ROWS: Final = TypeAdapter(list[object])


class _ScheduleCheck:
    """The hour and table version ``scheduled_pricing`` was last applied at."""

    __slots__ = ("checked", "listeners", "lock")

    def __init__(self) -> None:
        self.checked: tuple[int, int, int, int] | None = None
        self.listeners: tuple[weakref.WeakMethod[Callable[[], None]], ...] = ()
        self.lock: Final = threading.Lock()


_SCHEDULE_CHECK: Final = _ScheduleCheck()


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
    updates: Final = without_overridden_price_variants(scheduled_prices, overrides, preserve_scheduled_precedence=True)
    # A masked variant may already be live if the flat rate was registered after the switch.
    return {name: value for name in scheduled_prices if _differs(row, name, value := updates.get(name))}


def _differs(row: Mapping[str, object], name: str, value: object) -> bool:
    if value is None:
        return name in row
    current: Final = row.get(name)
    if current != value:
        return True
    if name == "off_peak_pricing":
        return _rate_block_changes_billability(current, value)
    if name == "tiered_pricing" and isinstance(current, list) and isinstance(value, list):
        return any(
            _rate_block_changes_billability(old, new)
            for old, new in zip(_TIER_ROWS.validate_python(current), _TIER_ROWS.validate_python(value))
        )
    return False


def _rate_block_changes_billability(current: object, value: object) -> bool:
    if not isinstance(current, Mapping) or not isinstance(value, Mapping):
        return False
    # Python equates False and True with 0 and 1, but billing rejects boolean rates.
    old_rates: Final = _RATE_BLOCK.validate_python(current)
    new_rates: Final = _RATE_BLOCK.validate_python(value)
    return any(isinstance(rate, bool) != isinstance(new_rates.get(key), bool) for key, rate in old_rates.items())


def _apply_scheduled_pricing(table: Mapping[str, object]) -> None:
    """Move due prices once per hour or table write, skipping ordinary writes during deployment replay."""
    seconds: Final = time.time()
    hour: Final = int(seconds // _SCHEDULE_CHECK_SECONDS)
    if _SCHEDULE_CHECK.checked == (hour, id(table), len(table), _WRITES.scheduled):
        return
    with _SCHEDULE_CHECK.lock:
        size: Final = len(table)
        scheduled_writes: Final = _WRITES.scheduled
        if _SCHEDULE_CHECK.checked == (hour, id(table), size, scheduled_writes):
            return
        now: Final = datetime.fromtimestamp(seconds, timezone.utc)
        scheduled: Final = {  # pyright: ignore[reportUnknownVariableType]  # a row is untyped JSON
            id(row): row  # pyright: ignore[reportUnknownArgumentType]  # a row is untyped JSON
            for row in tuple(table.values())
            if isinstance(row, dict) and SCHEDULED_PRICING in row
        }
        moved: Final = tuple((row, prices) for row in scheduled.values() if (prices := _due_prices(row, now)))  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # a row is untyped JSON
        for row, prices in moved:  # pyright: ignore[reportUnknownVariableType]  # a row is untyped JSON
            row.update({name: value for name, value in prices.items() if value is not None})  # pyright: ignore[reportUnknownMemberType]  # a row is untyped JSON
            for name in (name for name, value in prices.items() if value is None):
                del row[name]
        alive: Final = tuple(
            (listener, drop) for listener in _SCHEDULE_CHECK.listeners if (drop := listener()) is not None
        )
        _SCHEDULE_CHECK.listeners = tuple(listener for listener, _ in alive)
        if moved:
            _WRITES.record(affects_scheduled_pricing=False)
            for _, drop_cached_prices in alive:
                drop_cached_prices()
        # A scheduled-pricing write during this scan leaves _WRITES.scheduled past scheduled_writes.
        _SCHEDULE_CHECK.checked = (hour, id(table), size, scheduled_writes)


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


def _has_scheduled_pricing(row: object) -> bool:
    return isinstance(row, dict) and SCHEDULED_PRICING in row


def write(rows: dict[str, object], written: Mapping[str, object]) -> None:
    """Writes one registration's rows into ``rows``, the published table."""
    affects_scheduled: Final = type(rows) is not dict or any(
        _has_scheduled_pricing(row) or _has_scheduled_pricing(rows.get(key)) for key, row in written.items()
    )
    size_before: Final = len(rows)
    rows.update(written)
    record_write(id(rows), size_before, len(rows), affects_scheduled)


def record_write(
    table_id: int | None = None,
    size_before: int | None = None,
    size_after: int | None = None,
    affects_scheduled_pricing: bool = True,
) -> None:
    """Moves the table version after a registration write."""
    if affects_scheduled_pricing or table_id is None or table_id != _REPLAY_TABLE.get():
        _WRITES.record()
        return
    _WRITES.record(affects_scheduled_pricing=False)
    if size_before is None or size_after is None:
        return
    if size_before == size_after:
        return
    checked: Final = _SCHEDULE_CHECK.checked
    if checked is None or checked[1] != table_id or checked[2] != size_before:
        return
    with _SCHEDULE_CHECK.lock:
        locked: Final = _SCHEDULE_CHECK.checked
        if locked is not None and locked[1] == table_id and locked[2] == size_before and locked[3] == _WRITES.scheduled:
            _SCHEDULE_CHECK.checked = (locked[0], table_id, size_after, locked[3])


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
            key: Final = (version, args, tuple(sorted(kwargs.items())))
            recent: Final = failures.get(key)
            if recent is not None and time.monotonic() - recent.failed_at < FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS:
                return recent.value
            try:
                return lasting(version, *args, **kwargs)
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
