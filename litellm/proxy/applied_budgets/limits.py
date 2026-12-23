"""The one place a limit edit reaches an applied budget, and the one place an entity's applied budgets are deleted."""

from collections.abc import Sequence
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString

from litellm.proxy.applied_budgets.entities import EntityType
from litellm.proxy.applied_budgets.state import routing
from litellm.proxy.applied_budgets.store import followed_state

# Runs after a user's legacy limit columns were written, on the same connection. A worker that follows a state taking
# no applied limit edits skips it, which is safe because the copy job waits for every worker before it copies a row.
# Past that gate the query reads the stored state itself. Rerunning it changes nothing.
APPLY_USER_LIMITS_SQL: Final[LiteralString] = """
WITH state AS (
    SELECT COALESCE(
        (SELECT mode || ':' || phase FROM "LiteLLM_AppliedBudgetMigration" WHERE id = 'applied_budgets'),
        'off:done'
    ) AS at
), users AS (
    SELECT u.user_id, 'applied-own:user:' || u.user_id AS budget_id, u.max_budget, u.rollover_max_budget,
        u.rollover_credit, u.budget_duration, u.budget_reset_at, u.tpm_limit, u.rpm_limit, u.max_parallel_requests,
        u.model_max_budget,
        (
            u.max_budget IS NOT NULL OR u.budget_duration IS NOT NULL OR u.tpm_limit IS NOT NULL
            OR u.rpm_limit IS NOT NULL OR u.max_parallel_requests IS NOT NULL
            OR COALESCE(u.model_max_budget, '{}') <> '{}'
        ) AS limited,
        (
            a.id IS NULL OR state.at = 'on:copying_limits' OR old.budget_duration IS DISTINCT FROM u.budget_duration
        ) AS restarts
    FROM "LiteLLM_UserTable" AS u
    CROSS JOIN state
    LEFT JOIN "LiteLLM_BudgetTable" AS old ON old.budget_id = 'applied-own:user:' || u.user_id
    LEFT JOIN "LiteLLM_AppliedBudget" AS a
        ON a.entity_type = 'user' AND a.entity_id = u.user_id AND a.budget_id = 'applied-own:user:' || u.user_id
    WHERE state.at IN ('on:copying_limits', 'on:moving_spend', 'on:done') AND u.user_id = ANY($1::text[])
    FOR UPDATE OF u
), budget AS (
    INSERT INTO "LiteLLM_BudgetTable" (
        budget_id, max_budget, rollover_max_budget, budget_duration, budget_reset_at, tpm_limit, rpm_limit,
        max_parallel_requests, model_max_budget, created_by, updated_by, updated_at
    )
    SELECT budget_id, max_budget, rollover_max_budget, budget_duration, TIMESTAMP '9999-12-31 00:00:00', tpm_limit,
        rpm_limit, max_parallel_requests, model_max_budget, 'applied_budgets', 'applied_budgets',
        NOW() AT TIME ZONE 'UTC'
    FROM users WHERE limited
    ON CONFLICT (budget_id) DO UPDATE SET
        max_budget = EXCLUDED.max_budget, rollover_max_budget = EXCLUDED.rollover_max_budget,
        budget_duration = EXCLUDED.budget_duration, tpm_limit = EXCLUDED.tpm_limit, rpm_limit = EXCLUDED.rpm_limit,
        max_parallel_requests = EXCLUDED.max_parallel_requests, model_max_budget = EXCLUDED.model_max_budget,
        updated_at = EXCLUDED.updated_at
), applied AS (
    INSERT INTO "LiteLLM_AppliedBudget" (
        id, entity_type, entity_id, budget_id, budget_reset_at, rollover_credit, updated_at
    )
    SELECT gen_random_uuid()::text, 'user', user_id, budget_id, budget_reset_at, rollover_credit,
        NOW() AT TIME ZONE 'UTC'
    FROM users WHERE limited
    ON CONFLICT (entity_type, entity_id, budget_id) DO UPDATE SET
        budget_reset_at = CASE
            WHEN (SELECT restarts FROM users WHERE users.user_id = EXCLUDED.entity_id)
            THEN EXCLUDED.budget_reset_at ELSE "LiteLLM_AppliedBudget".budget_reset_at END,
        updated_at = EXCLUDED.updated_at
), removed AS (
    DELETE FROM "LiteLLM_AppliedBudget" AS gone USING users
    WHERE NOT users.limited AND gone.entity_type = 'user' AND gone.entity_id = users.user_id
        AND gone.budget_id = users.budget_id
    RETURNING gone.entity_id, gone.budget_id, gone.spend, gone.unrecorded_total_spend
), returned_spend AS (
    UPDATE "LiteLLM_UserTable" AS u
    SET spend = u.spend + removed.spend, total_spend = u.total_spend + removed.unrecorded_total_spend
    FROM removed
    WHERE u.user_id = removed.entity_id AND (removed.spend <> 0 OR removed.unrecorded_total_spend <> 0)
), removed_budget AS (
    DELETE FROM "LiteLLM_BudgetTable" AS gone USING removed WHERE gone.budget_id = removed.budget_id
)
SELECT user_id FROM users
"""

DELETE_APPLIED_BUDGETS_SQL: Final[LiteralString] = """
WITH gone AS (
    DELETE FROM "LiteLLM_AppliedBudget" WHERE entity_type = $1 AND entity_id = ANY($2::text[]) RETURNING budget_id
)
DELETE FROM "LiteLLM_BudgetTable" WHERE budget_id IN (SELECT budget_id FROM gone) AND budget_id LIKE 'applied-own:%'
"""


class LimitsDatabase(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> object: ...

    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


class _UserId(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str


_USER_IDS: Final[TypeAdapter[Sequence[_UserId]]] = TypeAdapter(Sequence[_UserId])


async def apply_user_limits(database: LimitsDatabase, user_ids: Sequence[str]) -> Sequence[str]:
    """Copies the limits ``user_ids`` hold onto their applied budgets when the stored state takes limit edits there.

    ``database`` is the caller's transaction when it has one, so the edit and its copy commit together. Returns the
    users whose applied budget changed, whose cached rows the caller evicts once that transaction has committed.
    """
    if not user_ids or "applied" not in routing(followed_state()).write_limits:
        return ()
    rows: Final = _USER_IDS.validate_python(await database.query_raw(APPLY_USER_LIMITS_SQL, sorted(set(user_ids))))
    return tuple(row.user_id for row in rows)


async def delete_applied_budgets(database: LimitsDatabase, entity_type: EntityType, entity_ids: Sequence[str]) -> None:
    """Drops every applied budget of deleted entities, which no foreign key does for them."""
    if entity_ids and followed_state().mode != "off":
        _ = await database.execute_raw(DELETE_APPLIED_BUDGETS_SQL, entity_type, list(entity_ids))
