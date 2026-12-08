import threading
from collections.abc import Callable, Mapping
from datetime import date, datetime, timezone
from itertools import chain
from typing import (
    Concatenate,
    Final,
    Generic,
    ParamSpec,
    TypeVar,
    cast,  # noqa: TID251  # Show container types after runtime checks without assuming item types.
)

from litellm.litellm_core_utils.get_model_cost_map import AliasedCostEntry

_SCHEDULED_PRICING: Final = "scheduled_pricing"
_METADATA: Final = frozenset({"effective_at", "source", _SCHEDULED_PRICING})
_WINDOW_RATE_FIELDS: Final = frozenset(
    {
        "input_cost_per_token",
        "output_cost_per_token",
        "output_cost_per_reasoning_token",
        "cache_read_input_token_cost",
        "cache_creation_input_token_cost",
    }
)

P: Final = ParamSpec("P")
R: Final = TypeVar("R")
CacheInfo: Final = TypeVar("CacheInfo")


def _is_bare_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _effective_at(value: object) -> datetime | None:
    if not isinstance(value, str) or _is_bare_date(value):
        return None
    try:
        moment: Final = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _scheduled_window(value: object) -> object:
    if not isinstance(value, Mapping):
        return value
    from litellm.litellm_core_utils.llm_cost_calc.utils import parse_scheduled_rate

    rates: Final = cast(Mapping[object, object], value)  # cast-ok: the mapping's keys and values need validation
    validated: Final = {
        key: rate
        for key, rate in rates.items()
        if key not in _WINDOW_RATE_FIELDS or parse_scheduled_rate(rate) is not None
    }
    if len(validated) != len(rates) and not _WINDOW_RATE_FIELDS.isdisjoint(validated):
        validated["_validated_scheduled_rates"] = True
    return validated


def _due_price_changes(row: Mapping[str, object], now: datetime) -> Mapping[str, object]:
    raw_schedule: Final = row.get(_SCHEDULED_PRICING)
    if not isinstance(raw_schedule, list):
        return {}
    schedule: Final = cast(list[object], raw_schedule)  # cast-ok: list checked above, items are inspected below
    registered: Final = row.registered_fields if isinstance(row, AliasedCostEntry) else frozenset[str]()
    protected: Final = registered if _SCHEDULED_PRICING not in registered else frozenset[str]()
    kept: Final = _METADATA | protected
    entries: Final = (
        cast(Mapping[object, object], entry)  # cast-ok: isinstance checks the mapping and keys and values stay objects
        for entry in schedule
        if isinstance(entry, Mapping)
    )
    dated: Final = tuple((_effective_at(entry.get("effective_at")), entry) for entry in entries)
    due: Final = sorted(
        ((moment, entry) for moment, entry in dated if moment is not None and moment <= now),
        key=lambda pair: pair[0],
    )
    prices: Final = dict(chain.from_iterable(entry.items() for _, entry in due))
    scheduled_prices: Final = {
        key: _scheduled_window(value) if key == "off_peak_pricing" else value
        for key, value in prices.items()
        if isinstance(key, str) and key not in kept
    }
    if not protected or not scheduled_prices:
        return {key: value for key, value in scheduled_prices.items() if _differs(row, key, value)}

    from litellm.utils import without_overridden_price_variants

    overrides: Final = {key: row.get(key) for key in protected}
    compatible_prices: Final = without_overridden_price_variants(
        scheduled_prices, overrides, preserve_scheduled_precedence=True
    )
    # A masked variant may already be live if the flat rate was registered after the switch.
    changes: Final = ((key, compatible_prices.get(key)) for key in scheduled_prices)
    return {key: value for key, value in changes if _differs(row, key, value)}


def _differs(row: Mapping[str, object], key: str, value: object) -> bool:
    if value is None:
        return key in row
    previous: Final = row.get(key)
    if previous != value:
        return True
    return key in ("off_peak_pricing", "tiered_pricing") and _has_boolean_change(previous, value)


def _has_boolean_change(before: object, after: object) -> bool:
    # Container equality treats booleans like 0 and 1, but pricing parsers can distinguish them.
    if isinstance(before, Mapping) and isinstance(after, Mapping):
        old_rates: Final = cast(Mapping[object, object], before)  # cast-ok: mapping checked above
        new_rates: Final = cast(Mapping[object, object], after)  # cast-ok: mapping checked above
        return any(_has_boolean_change(old_rates.get(key), value) for key, value in new_rates.items())
    if isinstance(before, list) and isinstance(after, list):
        old_tiers: Final = cast(list[object], before)  # cast-ok: list checked above
        new_tiers: Final = cast(list[object], after)  # cast-ok: list checked above
        return any(_has_boolean_change(old, new) for old, new in zip(old_tiers, new_tiers))
    return isinstance(before, bool) != isinstance(after, bool)


def _row_with_scheduled_prices(row: Mapping[str, object], prices: Mapping[str, object]) -> Mapping[str, object]:
    updated: Final = {
        **{key: value for key, value in row.items() if key not in prices},
        **{key: value for key, value in prices.items() if value is not None},
    }
    return AliasedCostEntry(updated, row.names, row.registered_fields) if isinstance(row, AliasedCostEntry) else updated


class ScheduledPrices:
    def __init__(self, epoch_seconds: Callable[[], float]) -> None:
        self._epoch_seconds: Final = epoch_seconds
        self._checked: tuple[int, int, int, int] | None = None
        self._version: int = 0
        self.write_lock: Final = threading.Lock()

    def refresh(
        self,
        table: dict[str, Mapping[str, object]],  # mutable-ok: publishes replacement rows into the public cost map
        writes: int,
        invalidate: Callable[[], None],
    ) -> int:
        now_seconds: Final = self._epoch_seconds()
        stamp: Final = (int(now_seconds // 3600), id(table), len(table), writes)
        if self._checked == stamp:
            return self._version
        with self.write_lock:
            checked_seconds: Final = self._epoch_seconds()
            checked_stamp: Final = (int(checked_seconds // 3600), id(table), len(table), writes)
            if self._checked == checked_stamp:
                return self._version
            now: Final = datetime.fromtimestamp(checked_seconds, timezone.utc)
            entries: Final = tuple(table.items())
            rows: Final = {id(row): row for _, row in entries if isinstance(row, dict) and _SCHEDULED_PRICING in row}
            replacements: Final = {
                identity: _row_with_scheduled_prices(row, prices)
                for identity, row in rows.items()
                if (prices := _due_price_changes(row, now))
            }
            if replacements:
                table.update({key: replacements[id(row)] for key, row in entries if id(row) in replacements})
                invalidate()
                self._version += 1
            # A concurrent table write must leave a different stamp for the next reader.
            self._checked = (*checked_stamp[:3], writes + bool(replacements))
            return self._version


class ScheduleCheckedCache(Generic[P, R, CacheInfo]):
    def __init__(
        self,
        cached: Callable[Concatenate[int, P], R],
        cache_clear: Callable[[], None],
        cache_info: Callable[[], CacheInfo],
        cache_parameters: Callable[[], Mapping[str, object]],
        uncached: Callable[P, R],
        refresh: Callable[[], int],
    ) -> None:
        self._cached: Final = cached
        self.cache_clear: Final = cache_clear
        self.cache_info: Final = cache_info
        self.cache_parameters: Final = cache_parameters
        self.__wrapped__: Final = uncached
        self._refresh: Final = refresh

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:  # kwargs-ok: forwards a ParamSpec unchanged
        return self._cached(self._refresh(), *args, **kwargs)
