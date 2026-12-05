"""How an off_peak_pricing block's windows, weekdays and weekday_timezone are read, shared by pricing and the
register_model warning so the warning flags exactly what pricing skips."""

from datetime import datetime, time, timezone
from types import MappingProxyType
from typing import Final
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_WEEKDAY_NUMBERS: Final = MappingProxyType(
    {
        "mon": 1,
        "monday": 1,
        "tue": 2,
        "tues": 2,
        "tuesday": 2,
        "wed": 3,
        "wednesday": 3,
        "thu": 4,
        "thur": 4,
        "thurs": 4,
        "thursday": 4,
        "fri": 5,
        "friday": 5,
        "sat": 6,
        "saturday": 6,
        "sun": 7,
        "sunday": 7,
    }
)


def utc_window_bounds(window: str) -> tuple[time, time] | None:
    try:
        start, end = window.split("-")
        return (
            datetime.strptime(start.strip(), "%H:%M").replace(tzinfo=timezone.utc).time(),
            datetime.strptime(end.strip(), "%H:%M").replace(tzinfo=timezone.utc).time(),
        )
    except (ValueError, AttributeError):
        return None


def weekday_number(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 1 <= value <= 7 else None
    if isinstance(value, str):
        return _WEEKDAY_NUMBERS.get(value.strip().lower())
    return None


def named_timezone(name: str) -> ZoneInfo | None:
    try:
        return ZoneInfo(name.strip())
    except (OSError, ValueError, ZoneInfoNotFoundError):
        return None
