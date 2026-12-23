"""Store the recipient snapshot in the same transaction as the organization's spend increment."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from itertools import chain
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString

from litellm.repositories.chunked_in import IN_LIST_CHUNK_SIZE


class BudgetEmailTransaction(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...
    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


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


_CHARGED: Final = """
SELECT org.organization_id,
       org.spend + COALESCE((
           SELECT applied.spend FROM "LiteLLM_AppliedBudget" applied
           WHERE applied.id = 'legacy-link:organization:' || org.organization_id
       ), 0) AS spend,
       org.metadata->'max_budget_alert_emails' AS recipients,
       budget.max_budget, budget.budget_reset_at
FROM "LiteLLM_OrganizationTable" org
JOIN "LiteLLM_BudgetTable" budget ON budget.budget_id = org.budget_id
WHERE org.organization_id = ANY($1::text[])
  AND org.metadata ? 'max_budget_alert_emails'
  AND budget.max_budget > 0 AND budget.max_budget < 'Infinity'::float8
"""
_INSERT: Final = """
INSERT INTO "LiteLLM_OrganizationBudgetEmail"
    (organization_id, period, budget_reset_at, spend, max_budget, percentage, pending)
SELECT organization_id, period, budget_reset_at, spend, max_budget, percentage, pending
FROM jsonb_to_recordset($1::jsonb) AS crossing(
    organization_id text, period text, budget_reset_at timestamp, spend float8,
    max_budget float8, percentage text, pending text[])
ON CONFLICT (organization_id, period, percentage) DO NOTHING
"""
_RESERVE: Final = """
WITH due AS (
    SELECT organization_id, period, percentage FROM "LiteLLM_OrganizationBudgetEmail"
    WHERE next_attempt_at <= CURRENT_TIMESTAMP
    ORDER BY next_attempt_at LIMIT 32 FOR UPDATE SKIP LOCKED
)
UPDATE "LiteLLM_OrganizationBudgetEmail" AS mail
SET next_attempt_at = CURRENT_TIMESTAMP + INTERVAL '60 seconds', attempt = attempt + 1
FROM due WHERE (mail.organization_id, mail.period, mail.percentage) =
               (due.organization_id, due.period, due.percentage)
RETURNING mail.*
"""
_RENEW: Final = """
UPDATE "LiteLLM_OrganizationBudgetEmail"
SET next_attempt_at = CURRENT_TIMESTAMP + INTERVAL '60 seconds'
WHERE organization_id = $1 AND period = $2 AND percentage = $3 AND attempt = $4 AND $5 = ANY(pending)
"""
_CLEAR_PENDING: Final = """
UPDATE "LiteLLM_OrganizationBudgetEmail"
SET pending = array_remove(pending, $5::text),
    next_attempt_at = CASE WHEN cardinality(pending) = 1 THEN NULL ELSE next_attempt_at END
WHERE organization_id = $1 AND period = $2 AND percentage = $3 AND attempt = $4 AND $5 = ANY(pending)
"""
_PRUNE: Final = """
WITH expired AS (
    SELECT mail.organization_id, mail.period, mail.percentage FROM "LiteLLM_OrganizationBudgetEmail" mail
    JOIN "LiteLLM_OrganizationTable" org USING (organization_id)
    JOIN "LiteLLM_BudgetTable" budget USING (budget_id)
    WHERE mail.next_attempt_at IS NULL AND mail.budget_reset_at < CURRENT_TIMESTAMP - INTERVAL '1 day'
      AND mail.budget_reset_at IS DISTINCT FROM budget.budget_reset_at
    ORDER BY mail.budget_reset_at LIMIT 32 FOR UPDATE OF mail SKIP LOCKED
)
DELETE FROM "LiteLLM_OrganizationBudgetEmail" mail USING expired
WHERE (mail.organization_id, mail.period, mail.percentage) = (expired.organization_id, expired.period, expired.percentage)
"""
_CROSSINGS: Final[TypeAdapter[tuple[BudgetCrossing, ...]]] = TypeAdapter(tuple[BudgetCrossing, ...])


async def charged_organizations(tx: BudgetEmailTransaction, ids: Sequence[str]) -> tuple[ChargedOrganization, ...]:
    pages: Final = [
        await tx.query_raw(_CHARGED, tuple(ids[start : start + IN_LIST_CHUNK_SIZE]))
        for start in range(0, len(ids), IN_LIST_CHUNK_SIZE)
    ]
    return tuple(map(ChargedOrganization.model_validate, chain.from_iterable(pages)))


async def record_crossings(tx: BudgetEmailTransaction, crossings: tuple[BudgetCrossing, ...]) -> None:
    if crossings:
        await tx.execute_raw(_INSERT, _CROSSINGS.dump_json(crossings).decode())


async def reserve_crossings(tx: BudgetEmailTransaction) -> tuple[ReservedCrossing, ...]:
    await tx.execute_raw(_PRUNE)
    return tuple(ReservedCrossing.model_validate(row) for row in await tx.query_raw(_RESERVE))


async def clear_pending_recipient(tx: BudgetEmailTransaction, crossing: ReservedCrossing, digest: str) -> None:
    await tx.execute_raw(
        _CLEAR_PENDING, crossing.organization_id, crossing.period, crossing.percentage, crossing.attempt, digest
    )


async def renew_recipient(tx: BudgetEmailTransaction, crossing: ReservedCrossing, digest: str) -> bool:
    return (
        await tx.execute_raw(
            _RENEW, crossing.organization_id, crossing.period, crossing.percentage, crossing.attempt, digest
        )
        == 1
    )
