"""Store the recipient snapshot in the same transaction as the organization's spend increment."""

from collections.abc import Sequence
from datetime import datetime
from itertools import chain
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.repositories import rows as database_rows
from litellm.repositories import transactions as database_transactions
from litellm.repositories.chunked_in import IN_LIST_CHUNK_SIZE


class ChargedOrganization(BaseModel):
    model_config = ConfigDict(frozen=True)
    organization_id: str
    budget_reset_at: datetime | None
    spend: float
    max_budget: float
    recipients: object


class BudgetCrossing(BaseModel):
    model_config = ConfigDict(frozen=True)
    organization_id: str
    period: str
    budget_reset_at: datetime | None
    spend: float
    max_budget: float
    percentage: str
    pending: tuple[str, ...]


class ReservedCrossing(BudgetCrossing):
    attempt: int


_CROSSINGS: Final[TypeAdapter[tuple[BudgetCrossing, ...]]] = TypeAdapter(tuple[BudgetCrossing, ...])


async def charged_organizations(
    tx: database_transactions.QueryTransaction, ids: Sequence[str]
) -> tuple[ChargedOrganization, ...]:
    pages: Final = [
        await database_rows.OrganizationBudgetEmailRowsRepository(tx).charged_organizations(
            tuple(ids[start : start + IN_LIST_CHUNK_SIZE])
        )
        for start in range(0, len(ids), IN_LIST_CHUNK_SIZE)
    ]
    return tuple(map(ChargedOrganization.model_validate, chain.from_iterable(pages)))


async def record_crossings(tx: database_transactions.QueryTransaction, crossings: tuple[BudgetCrossing, ...]) -> None:
    if crossings:
        await database_rows.OrganizationBudgetEmailRowsRepository(tx).record_crossings(
            _CROSSINGS.dump_json(crossings).decode()
        )


async def reserve_crossings(tx: database_transactions.QueryTransaction) -> tuple[ReservedCrossing, ...]:
    await database_rows.OrganizationBudgetEmailRowsRepository(tx).prune_crossings()
    return tuple(
        ReservedCrossing.model_validate(row)
        for row in await database_rows.OrganizationBudgetEmailRowsRepository(tx).reserve_crossings()
    )


async def clear_pending_recipient(
    tx: database_transactions.QueryTransaction, crossing: ReservedCrossing, digest: str
) -> None:
    await database_rows.OrganizationBudgetEmailRowsRepository(tx).clear_pending_recipient(
        crossing.organization_id, crossing.period, crossing.percentage, crossing.attempt, digest
    )


async def renew_recipient(tx: database_transactions.QueryTransaction, crossing: ReservedCrossing, digest: str) -> bool:
    return (
        await database_rows.OrganizationBudgetEmailRowsRepository(tx).renew_recipient(
            crossing.organization_id, crossing.period, crossing.percentage, crossing.attempt, digest
        )
        == 1
    )
