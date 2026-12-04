import time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final

import pytest
from pydantic import TypeAdapter, ValidationError

from litellm.models.budget import BudgetLimit, BudgetLimitList, TeamBudgetLimitList
from litellm.models.budget_schedule import (
    BudgetSchedule,
    resolve_schedules_at,
    schedule_clock,
    scheduled_period,
    window_counter_name,
)
from litellm.proxy import _types

BERLIN: Final = "Europe/Berlin"
WEEKDAYS: Final = ("mon", "tue", "wed", "thu", "fri")


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


TEAM_LIMITS: Final[TypeAdapter[list[BudgetLimit]]] = TypeAdapter(TeamBudgetLimitList)


def _team_limits(*windows: Mapping[str, object]) -> list[BudgetLimit]:
    return TEAM_LIMITS.validate_python(list(windows))


WORKDAY_MORNING: Final = BudgetSchedule(timezone=BERLIN, days=WEEKDAYS, start="08:00", end="13:00")
WORKDAY_AFTERNOON: Final = BudgetSchedule(timezone=BERLIN, days=WEEKDAYS, start="13:00", end="18:00")
WORKDAY_NIGHT: Final = BudgetSchedule(timezone=BERLIN, days=WEEKDAYS, start="18:00", end="08:00")
WEEKEND_DAY: Final = BudgetSchedule(timezone=BERLIN, days=("sat", "sun"), start="08:00", end="08:00")


@pytest.mark.parametrize(
    "schedule, at, period",
    [
        (WORKDAY_MORNING, "2026-11-25T07:00:00", ("2026-11-25T07:00:00", "2026-11-25T12:00:00")),
        (WORKDAY_MORNING, "2026-11-25T11:59:59", ("2026-11-25T07:00:00", "2026-11-25T12:00:00")),
        (WORKDAY_MORNING, "2026-11-25T12:00:00", None),
        (WORKDAY_AFTERNOON, "2026-11-25T12:00:00", ("2026-11-25T12:00:00", "2026-11-25T17:00:00")),
        (WORKDAY_NIGHT, "2026-11-25T23:30:00", ("2026-11-25T17:00:00", "2026-11-26T07:00:00")),
        (WORKDAY_NIGHT, "2026-11-26T06:59:00", ("2026-11-25T17:00:00", "2026-11-26T07:00:00")),
        (WORKDAY_NIGHT, "2026-11-28T06:00:00", ("2026-11-27T17:00:00", "2026-11-28T07:00:00")),
        (WORKDAY_NIGHT, "2026-11-28T08:00:00", None),
        (WORKDAY_MORNING, "2026-11-28T08:00:00", None),
        (WEEKEND_DAY, "2026-11-28T07:00:00", ("2026-11-28T07:00:00", "2026-11-29T07:00:00")),
        (WEEKEND_DAY, "2026-11-29T07:00:00", ("2026-11-29T07:00:00", "2026-11-30T07:00:00")),
        (WEEKEND_DAY, "2026-11-30T07:00:00", None),
    ],
    ids=[
        "morning_starts_inclusive",
        "morning_last_second",
        "morning_ends_exclusive",
        "afternoon_starts_at_morning_end",
        "night_before_midnight",
        "night_after_midnight_is_same_period",
        "friday_night_runs_into_saturday",
        "no_workday_night_on_saturday",
        "no_workday_morning_on_saturday",
        "weekend_saturday_full_day",
        "weekend_sunday_is_a_fresh_period",
        "weekend_ends_monday_morning",
    ],
)
def test_period_at_resolves_local_wall_clock_periods(
    schedule: BudgetSchedule, at: str, period: tuple[str, str] | None
) -> None:
    expected: Final = None if period is None else (_utc(period[0]), _utc(period[1]))
    assert schedule.period_at(_utc(at)) == expected


@pytest.mark.parametrize(
    "at, hours",
    [("2026-03-29T03:00:00", 13), ("2026-10-25T03:00:00", 15)],
    ids=["spring_forward_shortens_the_night", "fall_back_lengthens_the_night"],
)
def test_dst_shift_lands_on_the_overnight_period(at: str, hours: int) -> None:
    night: Final = BudgetSchedule(timezone=BERLIN, start="18:00", end="08:00")
    period: Final = night.period_at(_utc(at))
    assert period is not None
    start, end = period
    assert (end - start).total_seconds() == hours * 3600


def test_daytime_boundaries_keep_their_local_time_across_dst() -> None:
    morning: Final = BudgetSchedule(timezone=BERLIN, start="08:00", end="13:00")
    before: Final = morning.period_at(_utc("2026-03-28T07:30:00"))
    after: Final = morning.period_at(_utc("2026-03-30T06:30:00"))
    assert before == (_utc("2026-03-28T07:00:00"), _utc("2026-03-28T12:00:00"))
    assert after == (_utc("2026-03-30T06:00:00"), _utc("2026-03-30T11:00:00"))


def test_next_start_skips_days_outside_the_schedule() -> None:
    assert WORKDAY_MORNING.next_start(_utc("2026-11-27T12:00:00")) == _utc("2026-11-30T07:00:00")


def test_scheduled_window_derives_a_stable_budget_duration() -> None:
    first, second = _team_limits(
        {"max_budget": 10, "schedule": {"timezone": BERLIN, "days": ["fri", "mon"], "start": "08:00", "end": "13:00"}},
        {"max_budget": 20, "budget_duration": "7d"},
    )
    assert first.budget_duration == "sched:Europe/Berlin:mon,fri:08:00-13:00"
    assert BudgetSchedule.from_label(first.budget_duration) == first.schedule
    assert second.budget_duration == "7d"
    assert _team_limits(first.model_dump(mode="json"))[0] == first


def test_full_workday_and_weekend_schedule_is_accepted() -> None:
    limits: Final = _team_limits(
        *(
            {"max_budget": budget, "schedule": schedule}
            for budget, schedule in (
                (10, WORKDAY_MORNING),
                (10, WORKDAY_AFTERNOON),
                (20, WORKDAY_NIGHT),
                (30, WEEKEND_DAY),
            )
        )
    )
    assert len({limit.budget_duration for limit in limits}) == 4


@pytest.mark.parametrize(
    "windows, message",
    [
        (
            [
                {"max_budget": 1, "schedule": {"timezone": BERLIN, "start": "08:00", "end": "13:00"}},
                {"max_budget": 1, "schedule": {"timezone": BERLIN, "days": ["sat"], "start": "12:00", "end": "14:00"}},
            ],
            "overlap",
        ),
        (
            [
                {"max_budget": 1, "schedule": {"timezone": BERLIN, "days": ["fri"], "start": "18:00", "end": "08:00"}},
                {"max_budget": 1, "schedule": {"timezone": BERLIN, "days": ["sat"], "start": "07:00", "end": "09:00"}},
            ],
            "overlap",
        ),
        (
            [
                {"max_budget": 1, "schedule": {"timezone": BERLIN, "days": ["sun"], "start": "18:00", "end": "08:00"}},
                {"max_budget": 1, "schedule": {"timezone": BERLIN, "days": ["mon"], "start": "07:00", "end": "09:00"}},
            ],
            "overlap",
        ),
        (
            [
                {"max_budget": 1, "schedule": {"timezone": BERLIN, "start": "08:00", "end": "13:00"}},
                {"max_budget": 1, "schedule": {"timezone": "UTC", "start": "13:00", "end": "18:00"}},
            ],
            r"Value error, All scheduled budget windows must use the same timezone \[",
        ),
        (
            [{"max_budget": 1, "schedule": {"timezone": "Mars/Base", "start": "08:00", "end": "13:00"}}],
            "Unknown timezone",
        ),
        (
            [{"max_budget": 1, "schedule": {"timezone": BERLIN, "days": (), "start": "08:00", "end": "13:00"}}],
            "weekday",
        ),
        (
            [
                {
                    "max_budget": 1,
                    "schedule": {"timezone": BERLIN, "days": ["mon", "mon"], "start": "08:00", "end": "13:00"},
                }
            ],
            "weekday",
        ),
        ([{"max_budget": 1, "schedule": {"timezone": BERLIN, "start": "08:00:30", "end": "13:00"}}], "HH:MM"),
        (
            [
                {
                    "max_budget": 1,
                    "budget_duration": "1d",
                    "schedule": {"timezone": BERLIN, "start": "08:00", "end": "13:00"},
                }
            ],
            "derived from schedule",
        ),
        ([{"max_budget": 1, "budget_duration": "sched:Europe/Berlin:mon:08:00-13:00"}], "Invalid budget_duration"),
    ],
    ids=[
        "same_hours_on_overlapping_days",
        "friday_night_overlaps_saturday_morning",
        "sunday_night_wraps_into_monday_morning",
        "mixed_timezones",
        "unknown_timezone",
        "no_days",
        "repeated_day",
        "seconds_in_time",
        "conflicting_budget_duration",
        "schedule_label_without_schedule",
    ],
)
def test_ambiguous_or_invalid_schedules_are_rejected(windows: list[dict[str, object]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _team_limits(*windows)


def test_schedules_are_rejected_outside_teams() -> None:
    with pytest.raises(ValidationError, match="only on teams"):
        TypeAdapter(BudgetLimitList).validate_python(
            [{"max_budget": 1, "schedule": {"timezone": BERLIN, "start": "08:00", "end": "13:00"}}]
        )


def test_each_period_gets_its_own_counter_name() -> None:
    label: Final = WORKDAY_MORNING.label()
    monday: Final = scheduled_period(label, _utc("2026-11-23T09:00:00"))
    tuesday: Final = scheduled_period(label, _utc("2026-11-24T09:00:00"))
    assert monday is not None and tuesday is not None
    assert window_counter_name(label, monday[0]) != window_counter_name(label, tuesday[0])
    assert window_counter_name(label, monday[0]) == window_counter_name(label, _utc("2026-11-23T07:00:00"))
    assert window_counter_name("7d", monday[0]) == "7d"


def test_charged_at_reads_naive_times_as_local_and_restores_the_clock() -> None:
    naive_local: Final = datetime(2026, 11, 25, 12, 0)
    with resolve_schedules_at(naive_local):
        assert schedule_clock() == naive_local.astimezone(timezone.utc)
    assert schedule_clock() != naive_local.astimezone(timezone.utc)


@pytest.mark.parametrize("request_type", ["NewTeamRequest", "UpdateTeamRequest"])
def test_team_requests_accept_scheduled_windows(request_type: str) -> None:
    request: Final = getattr(_types, request_type).model_validate(
        {
            "team_id": "t",
            "budget_limits": [{"max_budget": 10, "schedule": WORKDAY_MORNING.model_dump(mode="json")}],
        }
    )
    assert request.budget_limits[0].budget_duration == WORKDAY_MORNING.label()


@pytest.fixture
def host_clock_25_hours_ahead_of_samoa(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TZ", "Pacific/Kiritimati")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.usefixtures("host_clock_25_hours_ahead_of_samoa")
def test_local_day_comes_from_the_schedule_timezone_not_the_host() -> None:
    late_wednesday: Final = BudgetSchedule(timezone="Pacific/Pago_Pago", days=("wed",), start="22:00", end="23:59")
    at: Final = _utc("2026-11-26T10:30:00")
    assert late_wednesday.period_at(at) == (_utc("2026-11-26T09:00:00"), _utc("2026-11-26T10:59:00"))
    assert late_wednesday.next_start(at) == _utc("2026-12-03T09:00:00")
    assert late_wednesday.next_start(_utc("2026-11-26T08:00:00")) == _utc("2026-11-26T09:00:00")


def test_next_start_called_at_a_start_returns_the_following_one() -> None:
    assert WORKDAY_MORNING.next_start(_utc("2026-11-25T07:00:00")) == _utc("2026-11-26T07:00:00")


def test_default_clock_compares_with_period_boundaries() -> None:
    now: Final = schedule_clock()
    assert WORKDAY_MORNING.next_start(now) > now


@pytest.mark.parametrize(
    "first, second, overlaps",
    [
        (("08:30", "09:15"), ("09:10", "10:00"), True),
        (("08:30", "09:15"), ("09:15", "10:00"), False),
        (("23:40", "00:20"), ("00:10", "01:00"), True),
    ],
    ids=["minutes_overlap", "minutes_touch", "overnight_minutes_overlap"],
)
def test_overlap_check_counts_minutes(first: tuple[str, str], second: tuple[str, str], overlaps: bool) -> None:
    windows: Final = [
        {"max_budget": 1, "schedule": {"timezone": BERLIN, "start": start, "end": end}}
        for start, end in (first, second)
    ]
    if not overlaps:
        assert len(_team_limits(*windows)) == 2
        return
    with pytest.raises(ValidationError, match="overlap"):
        _team_limits(*windows)


def test_overlap_error_names_both_windows() -> None:
    with pytest.raises(ValidationError) as error:
        _team_limits(
            {"max_budget": 1, "schedule": {"timezone": BERLIN, "start": "08:00", "end": "13:00"}},
            {"max_budget": 1, "schedule": {"timezone": BERLIN, "start": "12:00", "end": "14:00"}},
        )
    assert (
        "Scheduled budget windows overlap: sched:Europe/Berlin:mon,tue,wed,thu,fri,sat,sun:08:00-13:00"
        " and sched:Europe/Berlin:mon,tue,wed,thu,fri,sat,sun:12:00-14:00"
    ) in str(error.value)


def _minute_schedule(start_minute: int, length: int) -> dict[str, object]:
    start: Final = f"{start_minute // 60:02d}:{start_minute % 60:02d}"
    end_minute: Final = (start_minute + length) % (24 * 60)
    end: Final = f"{end_minute // 60:02d}:{end_minute % 60:02d}"
    return {"max_budget": 1, "schedule": {"timezone": "UTC", "days": ["mon"], "start": start, "end": end}}


def test_hundreds_of_back_to_back_periods_are_accepted() -> None:
    assert len(_team_limits(*(_minute_schedule(minute, 1) for minute in range(0, 600)))) == 600


def test_an_overlap_among_many_periods_names_the_earlier_window_first() -> None:
    windows: Final = [*(_minute_schedule(minute, 1) for minute in range(0, 600)), _minute_schedule(300, 2)]
    with pytest.raises(
        ValidationError,
        match="Scheduled budget windows overlap: sched:UTC:mon:05:00-05:01 and sched:UTC:mon:05:00-05:02",
    ):
        _team_limits(*windows)


def test_key_and_user_lists_reject_schedules_before_checking_them() -> None:
    with pytest.raises(ValidationError) as error:
        TypeAdapter(BudgetLimitList).validate_python([_minute_schedule(0, 10), _minute_schedule(5, 10)])
    assert "only on teams" in str(error.value)
    assert "overlap" not in str(error.value)


@pytest.mark.parametrize(
    "monday, overlaps",
    [(("08:00", "09:00"), False), (("00:00", "00:01"), True)],
    ids=["touches_the_end_of_sunday_night", "overlaps_the_first_minute_after_the_wrap"],
)
def test_sunday_night_wraps_into_monday_with_exact_edges(monday: tuple[str, str], overlaps: bool) -> None:
    windows: Final = [
        {"max_budget": 1, "schedule": {"timezone": BERLIN, "days": ["sun"], "start": "18:00", "end": "08:00"}},
        {"max_budget": 1, "schedule": {"timezone": BERLIN, "days": ["mon"], "start": monday[0], "end": monday[1]}},
    ]
    if not overlaps:
        assert len(_team_limits(*windows)) == 2
        return
    with pytest.raises(ValidationError, match="overlap"):
        _team_limits(*windows)


@pytest.mark.parametrize(
    "at, active",
    [("2026-10-25T00:15:00", "before"), ("2026-10-25T00:45:00", "after"), ("2026-10-25T01:15:00", "after")],
    ids=["first_0215", "first_0245", "repeated_0215"],
)
def test_periods_meeting_at_a_repeated_local_time_never_overlap(at: str, active: str) -> None:
    periods: Final = {
        "before": BudgetSchedule(timezone=BERLIN, start="01:00", end="02:30").period_at(_utc(at)),
        "after": BudgetSchedule(timezone=BERLIN, start="02:30", end="04:00").period_at(_utc(at)),
    }
    expected: Final = {
        "before": (_utc("2026-10-24T23:00:00"), _utc("2026-10-25T00:30:00")),
        "after": (_utc("2026-10-25T00:30:00"), _utc("2026-10-25T03:00:00")),
    }
    assert periods == {active: expected[active], ("after" if active == "before" else "before"): None}


def test_periods_meeting_at_a_skipped_local_time_leave_no_gap() -> None:
    before: Final = BudgetSchedule(timezone=BERLIN, start="01:00", end="02:30")
    after: Final = BudgetSchedule(timezone=BERLIN, start="02:30", end="04:00")
    assert before.period_at(_utc("2026-03-29T00:30:00")) == (_utc("2026-03-29T00:00:00"), _utc("2026-03-29T01:00:00"))
    assert after.period_at(_utc("2026-03-29T01:00:00")) == (_utc("2026-03-29T01:00:00"), _utc("2026-03-29T02:00:00"))


def test_a_skipped_start_time_still_leaves_the_period_active_after_the_jump() -> None:
    closed: Final = BudgetSchedule(timezone=BERLIN, start="02:30", end="03:15")
    assert closed.period_at(_utc("2026-03-29T01:10:00")) == (_utc("2026-03-29T01:00:00"), _utc("2026-03-29T01:15:00"))


def test_a_start_one_minute_before_the_skipped_hour_ends_maps_to_the_jump() -> None:
    late: Final = BudgetSchedule(timezone=BERLIN, start="02:59", end="03:30")
    assert late.period_at(_utc("2026-03-29T01:10:00")) == (_utc("2026-03-29T01:00:00"), _utc("2026-03-29T01:30:00"))


def test_a_scheduled_window_documents_the_same_shape_for_requests_and_responses() -> None:
    """A model whose request and response schemas differ is split in two in the OpenAPI document."""
    limit: Final = TypeAdapter(BudgetLimit)
    assert limit.json_schema(mode="validation") == limit.json_schema(mode="serialization")
    assert limit.dump_python(limit.validate_python({"max_budget": 1, "schedule": WORKDAY_MORNING}), mode="json")[
        "schedule"
    ] == {"timezone": BERLIN, "days": list(WEEKDAYS), "start": "08:00", "end": "13:00"}


def test_team_request_schema_lets_a_scheduled_window_omit_budget_duration() -> None:
    assert "budget_duration" in TypeAdapter(BudgetLimit).json_schema()["required"]
    limits: Final = TypeAdapter(TeamBudgetLimitList)
    assert limits.json_schema()["$defs"]["TeamBudgetLimit"]["required"] == ["max_budget"]
    assert limits.validate_python([{"max_budget": 1, "schedule": WORKDAY_MORNING}])[0].schedule == (WORKDAY_MORNING)
    with pytest.raises(ValidationError, match="budget_duration"):
        limits.validate_python([{"max_budget": 1}])
