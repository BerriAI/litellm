from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.accounting.tier_clock import new_row_period_start, tier_period_start

_NOW: Final = datetime(2026, 11, 2, 12, tzinfo=timezone.utc)
_LAST_RESET: Final = _NOW - timedelta(hours=3)


@pytest.mark.parametrize(
    ("duration", "reset_at", "expected"),
    [
        ("1d", _NOW + timedelta(hours=1), _LAST_RESET),
        ("1d", _NOW - timedelta(hours=1), _NOW - timedelta(hours=1)),
        ("1d", _NOW, _NOW),
        (None, _NOW - timedelta(hours=1), _LAST_RESET),
        ("1d", None, _LAST_RESET),
    ],
    ids=["period-running", "reset-overdue", "reset-due-now", "no-duration", "no-reset-scheduled"],
)
def test_a_row_created_on_a_tier_starts_in_the_period_the_tier_is_in_at_that_moment(
    duration: str | None, reset_at: datetime | None, expected: datetime
) -> None:
    tier: Final = SimpleNamespace(
        budget_duration=duration, budget_reset_at=reset_at, budget_period_start=_LAST_RESET.replace(tzinfo=None)
    )

    assert tier_period_start(tier, _NOW) == expected


def test_a_tier_never_reset_gives_a_new_row_no_period_start() -> None:
    tier: Final = SimpleNamespace(budget_duration="1d", budget_reset_at=_NOW + timedelta(hours=1), budget_period_start=None)

    assert tier_period_start(tier, _NOW) is None


@pytest.mark.asyncio
async def test_a_new_row_takes_its_tiers_period_start_and_none_without_a_tier() -> None:
    budgets: Final = MagicMock()
    budgets.find_unique = AsyncMock(
        side_effect=lambda where: (
            SimpleNamespace(budget_duration="1d", budget_reset_at=None, budget_period_start=_LAST_RESET)
            if where == {"budget_id": "tier"}
            else None
        )
    )

    assert await new_row_period_start(budgets, "tier", _NOW) == _LAST_RESET
    assert await new_row_period_start(budgets, "deleted-tier", _NOW) is None
    assert await new_row_period_start(budgets, None, _NOW) is None
