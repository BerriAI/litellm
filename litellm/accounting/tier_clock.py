from datetime import datetime, timezone
from typing import Final

from pydantic import BaseModel, ConfigDict

from litellm.repositories.prisma_protocols import TableActions


class TierClock(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    budget_duration: str | None = None
    budget_reset_at: datetime | None = None
    budget_period_start: datetime | None = None


def as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def tier_period_start(tier: object, now: datetime) -> datetime | None:
    """When the current period of a budget tier started, for a row created on it at ``now``. A tier past its reset
    time already started its next period then, though the reset job has not recorded it yet, and a row created
    before that reset commits is never seen by the reset."""
    clock: Final = TierClock.model_validate(tier)
    reset_at: Final = None if clock.budget_reset_at is None else as_utc(clock.budget_reset_at)
    if clock.budget_duration is not None and reset_at is not None and reset_at <= now:
        return reset_at
    return None if clock.budget_period_start is None else as_utc(clock.budget_period_start)


async def new_row_period_start(budgets: TableActions[object], budget_id: str | None, now: datetime) -> datetime | None:
    """The ``budget_period_start`` of a row created at ``now`` on budget tier ``budget_id``, so a charge served before the
    tier's last reset and delivered once the row exists stays out of the period that reset started."""
    if budget_id is None:
        return None
    tier: Final = await budgets.find_unique(where={"budget_id": budget_id})
    return None if tier is None else tier_period_start(tier, now)
