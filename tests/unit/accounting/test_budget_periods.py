import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.accounting.budget_periods import (
    PeriodClock,
    ProjectedDelivery,
    current_period_starts,
    served_at,
    split_closed_periods,
)
from litellm.accounting.delivery_projection import sum_contributions
from litellm.accounting.projection import Contribution, project

_PERIOD_START: Final = datetime(2026, 11, 2, tzinfo=timezone.utc)
_KEY: Final = ("LiteLLM_VerificationToken", (("token", "key"),))
_TEAM: Final = ("LiteLLM_TeamTable", (("team_id", "team"),))
_CUSTOMER: Final = ("LiteLLM_EndUserTable", (("user_id", "customer"),))
_CLOCK: Final = PeriodClock(None, lambda: _PERIOD_START + timedelta(hours=1), False)


def _delivery(served: datetime | None, spend: float, key: str = "key") -> ProjectedDelivery:
    row: Final = {
        "request_id": f"request-{spend}-{key}",
        "startTime": _PERIOD_START.isoformat(),
        "api_key": key,
        "team_id": "team",
        "spend": spend,
        "metadata": {"accounting_entities": {"api_key": key, "team_id": "team", "end_user": "customer"}},
    }
    return ProjectedDelivery(served, project(row))


def _transaction(clocks: Mapping[str, tuple[Mapping[str, object], ...]]) -> MagicMock:
    async def query(statement: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if statement.startswith("SELECT 1 AS locked"):
            return ()
        first_table: Final = re.search(r'"(LiteLLM_\w+)"', statement)
        return clocks.get(first_table.group(1), ()) if first_table else ()

    transaction: Final = MagicMock()
    transaction.query_raw = AsyncMock(side_effect=query)
    return transaction


def _spend(contributions: tuple[Contribution, ...]) -> Mapping[tuple[str, tuple[tuple[str, str], ...]], float]:
    return {(item.table, item.key): float(dict(item.increments).get("spend", 0)) for item in contributions}


@pytest.mark.parametrize(
    ("served", "closed"),
    [
        (_PERIOD_START - timedelta(microseconds=1), True),
        (_PERIOD_START, False),
        (_PERIOD_START + timedelta(hours=1), False),
        (None, False),
    ],
    ids=["before-the-period", "at-its-start", "inside-it", "unknown-time"],
)
def test_only_a_charge_served_before_its_entitys_period_start_leaves_that_entitys_period_spend(
    served: datetime | None, closed: bool
) -> None:
    delivery: Final = _delivery(served, 0.25)

    charges: Final = split_closed_periods((delivery,), {_KEY: _PERIOD_START})

    current: Final = _spend(charges.current)
    assert current[_KEY] == (0 if closed else 0.25)
    assert current[_TEAM] == 0.25, "an entity without a budget period keeps every charge"
    assert _spend(charges.closed) == ({_KEY: 0.25} if closed else {})
    unchanged: Final = tuple(
        item for item in delivery.contributions if item.table not in (_KEY[0], _TEAM[0], _CUSTOMER[0])
    )
    assert unchanged and all(item in charges.current for item in unchanged), "daily rows keep every charge"


def test_each_delivery_is_judged_by_its_own_served_time() -> None:
    late: Final = _delivery(_PERIOD_START - timedelta(hours=1), 0.25)
    current: Final = _delivery(_PERIOD_START + timedelta(hours=1), 0.5)

    charges: Final = split_closed_periods((late, current), {_KEY: _PERIOD_START, _TEAM: _PERIOD_START})

    totals: Final = _spend(sum_contributions(charges.current))
    assert (totals[_KEY], totals[_TEAM]) == (0.5, 0.5)
    assert _spend(sum_contributions(charges.closed)) == {_KEY: 0.25, _TEAM: 0.25}


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            {"startTime": "2026-11-01T23:59:50+00:00", "endTime": "2026-11-02T00:00:10+00:00"},
            datetime(2026, 11, 2, 0, 0, 10, tzinfo=timezone.utc),
        ),
        (
            {"startTime": "2026-11-01T23:57:00+00:00", "request_duration_ms": 300000},
            datetime(2026, 11, 2, 0, 2, tzinfo=timezone.utc),
        ),
        ({"startTime": "2026-11-01T23:59:50+00:00"}, datetime(2026, 11, 1, 23, 59, 50, tzinfo=timezone.utc)),
        (
            {"startTime": "2026-11-01T23:59:50+00:00", "request_duration_ms": "unknown"},
            datetime(2026, 11, 1, 23, 59, 50, tzinfo=timezone.utc),
        ),
        (
            {"startTime": "2026-11-01T23:59:50+00:00", "request_duration_ms": -5000},
            datetime(2026, 11, 1, 23, 59, 50, tzinfo=timezone.utc),
        ),
        ({"endTime": "2026-11-02T08:00:00+08:00"}, datetime(2026, 11, 2, tzinfo=timezone.utc)),
        ({"endTime": "2026-11-02T00:00:10"}, datetime(2026, 11, 2, 0, 0, 10, tzinfo=timezone.utc)),
        ({"endTime": "not a time"}, None),
        ({}, None),
    ],
    ids=[
        "request-end",
        "start-plus-duration",
        "start-without-duration",
        "unparseable-duration",
        "negative-duration",
        "other-offset",
        "naive-is-utc",
        "unparseable",
        "missing",
    ],
)
def test_a_charge_is_served_when_its_request_ended(row: Mapping[str, object], expected: datetime | None) -> None:
    assert served_at(row) == expected


_EARLIER_RESET: Final = _PERIOD_START - timedelta(days=3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("duration", "reset_at", "recorded_start", "team_start"),
    [
        ("1d", _PERIOD_START + timedelta(days=1), _PERIOD_START, _PERIOD_START),
        ("1d", _PERIOD_START + timedelta(days=1), _EARLIER_RESET, _EARLIER_RESET),
        ("5d", _PERIOD_START + timedelta(days=5), None, None),
        ("7d", _PERIOD_START, _EARLIER_RESET, _PERIOD_START),
        ("7d", _PERIOD_START.replace(tzinfo=None), _EARLIER_RESET, _PERIOD_START),
        ("1d", _PERIOD_START + timedelta(days=1), _PERIOD_START.replace(tzinfo=None), _PERIOD_START),
        (None, _PERIOD_START, _EARLIER_RESET, _EARLIER_RESET),
        ("not-a-duration", _PERIOD_START, _EARLIER_RESET, _EARLIER_RESET),
        ("1d", None, None, None),
    ],
    ids=[
        "recorded-reset",
        "edited-since-reset",
        "never-reset",
        "reset-due",
        "naive-reset-due",
        "naive-recorded-reset",
        "due-without-duration",
        "due-with-unknown-duration",
        "no-clock",
    ],
)
async def test_a_period_starts_at_the_last_reset_or_at_a_due_one(
    duration: str | None, reset_at: datetime | None, recorded_start: datetime | None, team_start: datetime | None
) -> None:
    transaction: Final = _transaction(
        {
            "LiteLLM_VerificationToken": (
                {
                    "k0": "key",
                    "budget_duration": "1d",
                    "budget_reset_at": _PERIOD_START + timedelta(days=1),
                    "budget_period_start": _PERIOD_START,
                },
            ),
            "LiteLLM_TeamTable": (
                {
                    "k0": "team",
                    "budget_duration": duration,
                    "budget_reset_at": reset_at,
                    "budget_period_start": recorded_start,
                },
            ),
        }
    )

    starts: Final = await current_period_starts(transaction, (_delivery(None, 0.25),), _CLOCK)

    assert starts == ({_KEY: _PERIOD_START, _TEAM: team_start} if team_start else {_KEY: _PERIOD_START})


@pytest.mark.asyncio
async def test_a_customer_charged_through_keys_with_different_budgets_starts_at_the_latest_period() -> None:
    weekly: Final = {
        "k0": "customer",
        "budget_duration": "7d",
        "budget_reset_at": _PERIOD_START + timedelta(days=6),
        "budget_period_start": _PERIOD_START - timedelta(days=1),
    }
    daily: Final = {
        "k0": "customer",
        "budget_duration": "1d",
        "budget_reset_at": _PERIOD_START + timedelta(days=1),
        "budget_period_start": _PERIOD_START,
    }
    transaction: Final = _transaction({"LiteLLM_EndUserTable": (daily, weekly)})

    starts: Final = await current_period_starts(
        transaction, (_delivery(None, 0.25, "weekly-key"), _delivery(None, 0.5, "daily-key")), _CLOCK
    )

    assert starts == {_CUSTOMER: _PERIOD_START}
