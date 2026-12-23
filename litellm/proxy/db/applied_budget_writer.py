"""Copies the budget a key is held to, and what it has spent, into LiteLLM_AppliedBudget.

Every copy replaces the row with the key's current totals instead of adding a charge, so a row that missed a
spend reset is correct again after the key's next charge.
"""

from collections.abc import Iterable, Mapping
from typing import Final, Protocol

from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.proxy.db.db_span import db_span

KEY_BUDGET_ID_PREFIX: Final = "applied:key:"
COPIED_BUDGET_AUTHOR: Final = "litellm:applied-budget-copy"

_COPY_KEY_BUDGETS_SQL: Final = """
WITH effective AS (
    SELECT v.token, v.spend, v.max_parallel_requests, b.soft_budget,
        COALESCE(v.max_budget, b.max_budget) AS max_budget,
        COALESCE(v.tpm_limit, b.tpm_limit) AS tpm_limit,
        COALESCE(v.rpm_limit, b.rpm_limit) AS rpm_limit,
        COALESCE(v.tpd_limit, b.tpd_limit) AS tpd_limit,
        COALESCE(NULLIF(v.model_max_budget, '{}'::jsonb), b.model_max_budget) AS model_max_budget,
        COALESCE(v.budget_duration, b.budget_duration) AS budget_duration,
        CASE WHEN v.budget_duration IS NULL THEN b.budget_reset_at ELSE v.budget_reset_at END AS budget_reset_at,
        CASE WHEN v.max_budget IS NULL AND v.tpm_limit IS NULL AND v.rpm_limit IS NULL AND v.tpd_limit IS NULL
            AND v.max_parallel_requests IS NULL AND v.budget_duration IS NULL AND v.model_max_budget = '{}'::jsonb
            THEN v.budget_id ELSE $2::text || v.token END AS applied_budget_id
    FROM "LiteLLM_VerificationToken" AS v
    LEFT JOIN "LiteLLM_BudgetTable" AS b ON b.budget_id = v.budget_id
    WHERE v.token = ANY($1::text[])
), own_budgets AS (
    INSERT INTO "LiteLLM_BudgetTable" AS stored (budget_id, max_budget, soft_budget, max_parallel_requests,
        tpm_limit, rpm_limit, tpd_limit, model_max_budget, budget_duration, created_at, created_by, updated_at,
        updated_by)
    SELECT applied_budget_id, max_budget, soft_budget, max_parallel_requests, tpm_limit, rpm_limit, tpd_limit,
        model_max_budget, budget_duration, NOW() AT TIME ZONE 'UTC', $3::text, NOW() AT TIME ZONE 'UTC', $3::text
    FROM effective WHERE applied_budget_id = $2::text || token ORDER BY token
    ON CONFLICT (budget_id) DO UPDATE SET max_budget = EXCLUDED.max_budget, soft_budget = EXCLUDED.soft_budget,
        max_parallel_requests = EXCLUDED.max_parallel_requests, tpm_limit = EXCLUDED.tpm_limit,
        rpm_limit = EXCLUDED.rpm_limit, tpd_limit = EXCLUDED.tpd_limit,
        model_max_budget = EXCLUDED.model_max_budget, budget_duration = EXCLUDED.budget_duration,
        updated_at = EXCLUDED.updated_at, updated_by = EXCLUDED.updated_by
    WHERE stored.created_by = EXCLUDED.created_by
        AND (stored.max_budget, stored.soft_budget, stored.max_parallel_requests, stored.tpm_limit,
        stored.rpm_limit, stored.tpd_limit, stored.model_max_budget, stored.budget_duration)
        IS DISTINCT FROM (EXCLUDED.max_budget, EXCLUDED.soft_budget, EXCLUDED.max_parallel_requests,
        EXCLUDED.tpm_limit, EXCLUDED.rpm_limit, EXCLUDED.tpd_limit, EXCLUDED.model_max_budget,
        EXCLUDED.budget_duration)
), replaced AS (
    DELETE FROM "LiteLLM_AppliedBudget" AS applied
    WHERE applied.entity_type = 'key' AND applied.entity_id = ANY($1::text[])
        AND NOT EXISTS (SELECT 1 FROM effective
            WHERE effective.token = applied.entity_id AND effective.applied_budget_id = applied.budget_id)
)
INSERT INTO "LiteLLM_AppliedBudget" (id, entity_type, entity_id, budget_id, spend, budget_reset_at, created_at,
    updated_at)
SELECT gen_random_uuid()::text, 'key', token, applied_budget_id, spend, budget_reset_at, NOW() AT TIME ZONE 'UTC',
    NOW() AT TIME ZONE 'UTC'
FROM effective WHERE applied_budget_id IS NOT NULL ORDER BY token
ON CONFLICT (entity_type, entity_id, budget_id) DO UPDATE SET spend = EXCLUDED.spend,
    budget_reset_at = EXCLUDED.budget_reset_at, updated_at = EXCLUDED.updated_at
"""


class _RawExecutor(Protocol):
    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


def copies_applied_budgets(settings: Mapping[str, object]) -> bool:
    return settings.get("applied_budgets_mode") == "copy"


async def copy_key_budgets(transaction: _RawExecutor, tokens: Iterable[str]) -> None:
    """Runs in the transaction that charged ``tokens``, whose row locks keep two pods from copying out of order."""
    async with db_span("copy_key_budgets", None):
        _ = await transaction.execute_raw("SAVEPOINT applied_budgets")
    try:
        _ = await transaction.execute_raw(
            _COPY_KEY_BUDGETS_SQL, sorted(tokens), KEY_BUDGET_ID_PREFIX, COPIED_BUDGET_AUTHOR
        )
    except Exception:  # noqa: BLE001  # nothing reads the copy yet, so it must never cost the key its charge
        async with db_span("copy_key_budgets", None):
            _ = await transaction.execute_raw("ROLLBACK TO SAVEPOINT applied_budgets")
        verbose_proxy_logger.exception("Could not copy key budgets to LiteLLM_AppliedBudget")
