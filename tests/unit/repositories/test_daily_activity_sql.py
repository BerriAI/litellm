from datetime import datetime, timezone
from typing import Final

import pytest

from litellm.repositories.daily_activity_sql import adjust_dates_for_timezone
from litellm.types.repositories.daily_activity import DailyActivityScope, DailyActivityTable


def test_scope_rejects_an_entity_field_not_allowed_for_its_table() -> None:
    with pytest.raises(ValueError, match="Invalid entity_id_field"):
        DailyActivityScope(
            table=DailyActivityTable.USER,
            entity_id_field="team_id",
            entity_ids=None,
            exclude_entity_ids=(),
            api_keys=None,
            start_date="2026-01-01",
            end_date="2026-01-31",
            model=None,
            timezone_offset_minutes=None,
        )


def test_timezone_adjustment_only_extends_an_opted_in_live_range() -> None:
    now = datetime(2026, 8, 6, 4, 30, tzinfo=timezone.utc)

    assert adjust_dates_for_timezone("2026-07-06", "2026-08-05", 420, include_current_utc_day=True, utc_now=now) == (
        "2026-07-06",
        "2026-08-06",
    )
    assert adjust_dates_for_timezone("2026-07-01", "2026-08-04", 420, include_current_utc_day=True, utc_now=now) == (
        "2026-07-01",
        "2026-08-04",
    )


@pytest.mark.parametrize("offset_minutes", [None, 0, -330, -540, -60, 240, 300, 480])
def test_timezone_adjustment_preserves_daily_bucket_dates(offset_minutes: int | None) -> None:
    assert adjust_dates_for_timezone("2026-05-29", "2026-05-29", offset_minutes) == (
        "2026-05-29",
        "2026-05-29",
    )


@pytest.mark.parametrize("offset_minutes", [-330, 480])
def test_timezone_adjustment_preserves_single_day_additivity(offset_minutes: int) -> None:
    days: Final = ("2026-05-29", "2026-05-30", "2026-05-31", "2026-06-01", "2026-06-02")
    single_day_ranges: Final = tuple(adjust_dates_for_timezone(day, day, offset_minutes) for day in days)
    multi_day_range: Final = adjust_dates_for_timezone(days[0], days[-1], offset_minutes)

    assert tuple(start for start, _ in single_day_ranges) == days
    assert tuple(end for _, end in single_day_ranges) == days
    assert (min(start for start, _ in single_day_ranges), max(end for _, end in single_day_ranges)) == multi_day_range


def test_timezone_adjustment_live_end_handles_offset_and_opt_in_cases() -> None:
    pt_evening: Final = datetime(2026, 8, 6, 4, 30, tzinfo=timezone.utc)
    ist_evening: Final = datetime(2026, 8, 5, 17, 0, tzinfo=timezone.utc)
    utc_noon: Final = datetime(2026, 8, 5, 12, 0, tzinfo=timezone.utc)

    assert adjust_dates_for_timezone(
        "2026-07-06", "2026-08-05", 420, include_current_utc_day=True, utc_now=pt_evening
    ) == ("2026-07-06", "2026-08-06")
    assert adjust_dates_for_timezone("2026-07-06", "2026-08-05", 420, utc_now=pt_evening) == (
        "2026-07-06",
        "2026-08-05",
    )
    assert adjust_dates_for_timezone(
        "2026-07-01", "2026-08-04", 420, include_current_utc_day=True, utc_now=pt_evening
    ) == ("2026-07-01", "2026-08-04")
    assert adjust_dates_for_timezone(
        "2026-07-07", "2026-08-06", -330, include_current_utc_day=True, utc_now=ist_evening
    ) == ("2026-07-07", "2026-08-06")
    assert adjust_dates_for_timezone(
        "2026-07-06", "2026-08-05", None, include_current_utc_day=True, utc_now=pt_evening
    ) == ("2026-07-06", "2026-08-05")
    assert adjust_dates_for_timezone("2026-07-06", "2026-08-05", 0, include_current_utc_day=True, utc_now=utc_noon) == (
        "2026-07-06",
        "2026-08-05",
    )
    assert adjust_dates_for_timezone(
        "2026-07-06", "2026-08-09", 420, include_current_utc_day=True, utc_now=pt_evening
    ) == ("2026-07-06", "2026-08-09")
