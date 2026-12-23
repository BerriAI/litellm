"""Where a flushed cost lands, decided by the stored state inside the flush's own transaction."""

from collections.abc import Mapping, Sequence
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString

from litellm.proxy.applied_budgets.store import followed_state

TOTAL_SPEND_INTERVAL_SECONDS: Final = 600
TOTAL_SPEND_BATCH_SIZE: Final = 500

# A user with applied budgets has the cost added to each of them and to nothing on the user row. Its lifetime spend
# waits on the first applied budget until RECORD_USER_TOTAL_SPEND_SQL moves it, so the user row is written about
# every ten minutes. Any other user gets the legacy write. Rows lock in id order, as every other flush does.
USER_SPEND_SQL: Final[LiteralString] = """
WITH state AS (
    SELECT COALESCE(
        (SELECT mode || ':' || phase FROM "LiteLLM_AppliedBudgetMigration" WHERE id = 'applied_budgets'),
        'off:done'
    ) AS at
), costs AS (
    SELECT c.user_id, c.cost FROM unnest($1::text[], $2::float8[]) AS c(user_id, cost)
), budgets AS (
    SELECT a.id, a.entity_id
    FROM "LiteLLM_AppliedBudget" AS a
    JOIN costs ON costs.user_id = a.entity_id
    CROSS JOIN state
    WHERE state.at IN ('on:moving_spend', 'on:done') AND a.entity_type = 'user'
    ORDER BY a.entity_id, a.id
    FOR UPDATE OF a
), first_budget AS (
    SELECT entity_id, MIN(id) AS id FROM budgets GROUP BY entity_id
), applied AS (
    UPDATE "LiteLLM_AppliedBudget" AS a
    SET spend = a.spend + costs.cost,
        unrecorded_total_spend = a.unrecorded_total_spend
            + CASE WHEN a.id = first_budget.id THEN costs.cost ELSE 0 END
    FROM budgets
    JOIN costs ON costs.user_id = budgets.entity_id
    JOIN first_budget ON first_budget.entity_id = budgets.entity_id
    WHERE a.id = budgets.id
), users AS (
    SELECT u.user_id
    FROM "LiteLLM_UserTable" AS u
    JOIN costs ON costs.user_id = u.user_id
    WHERE NOT EXISTS (SELECT 1 FROM first_budget WHERE first_budget.entity_id = u.user_id)
    ORDER BY u.user_id
    FOR UPDATE OF u
)
UPDATE "LiteLLM_UserTable" AS u
SET spend = u.spend + costs.cost, total_spend = u.total_spend + costs.cost
FROM users
JOIN costs ON costs.user_id = users.user_id
WHERE u.user_id = users.user_id
"""

RECORD_USER_TOTAL_SPEND_SQL: Final[LiteralString] = """
WITH due AS (
    SELECT a.id, a.entity_id, a.unrecorded_total_spend AS amount
    FROM "LiteLLM_AppliedBudget" AS a
    WHERE a.entity_type = 'user' AND a.unrecorded_total_spend <> 0
    ORDER BY a.id
    LIMIT $1::int
    FOR UPDATE OF a SKIP LOCKED
), cleared AS (
    UPDATE "LiteLLM_AppliedBudget" AS a SET unrecorded_total_spend = 0 FROM due WHERE a.id = due.id
)
UPDATE "LiteLLM_UserTable" AS u
SET total_spend = u.total_spend + moved.amount
FROM (SELECT entity_id, SUM(amount) AS amount FROM due GROUP BY entity_id) AS moved
WHERE u.user_id = moved.entity_id
"""


OWN_USER_SPEND_SQL: Final[LiteralString] = """
SELECT entity_id, spend
FROM "LiteLLM_AppliedBudget"
WHERE entity_type = 'user' AND entity_id = ANY($1::text[]) AND budget_id = 'applied-own:user:' || entity_id
"""


# One statement, so a spend move between the two tables is never seen half done.
USER_PERIOD_SPEND_SQL: Final[LiteralString] = """
SELECT u.user_id AS entity_id, u.spend + COALESCE(a.spend, 0) AS spend
FROM "LiteLLM_UserTable" AS u
LEFT JOIN "LiteLLM_AppliedBudget" AS a
    ON a.entity_type = 'user' AND a.entity_id = u.user_id AND a.budget_id = 'applied-own:user:' || u.user_id
WHERE u.user_id = ANY($1::text[])
"""


class _EntitySpend(BaseModel):
    model_config = ConfigDict(frozen=True)

    entity_id: str
    spend: float


_ENTITY_SPEND: Final[TypeAdapter[Sequence[_EntitySpend]]] = TypeAdapter(Sequence[_EntitySpend])


class SpendReader(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> object: ...


class SpendBatch(Protocol):
    def execute_raw(self, query: LiteralString, *args: object) -> None: ...


class SpendDatabase(Protocol):
    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


def flush_decides_destination() -> bool:
    """Whether this worker lets the flush statement pick the side. A worker that follows ``off`` writes as before."""
    return followed_state().mode != "off"


def add_user_spend(batch: SpendBatch, costs: Mapping[str, float]) -> None:
    user_ids: Final = sorted(costs)
    batch.execute_raw(USER_SPEND_SQL, user_ids, [costs[user_id] for user_id in user_ids])


async def record_user_total_spend(database: SpendDatabase) -> int:
    """Moves waiting lifetime spend onto user rows in batches. Returns how many user rows it raised."""
    if not flush_decides_destination():
        return 0
    recorded = 0  # rebind-ok: counts across batches
    while moved := await database.execute_raw(RECORD_USER_TOTAL_SPEND_SQL, TOTAL_SPEND_BATCH_SIZE):
        recorded += moved
    return recorded


async def own_user_spend(database: SpendReader, user_ids: Sequence[str]) -> Mapping[str, float]:
    """The period spend each user's own applied budget holds, which a reset closes together with the user row's."""
    if not user_ids or not flush_decides_destination():
        return {}
    rows: Final = _ENTITY_SPEND.validate_python(await database.query_raw(OWN_USER_SPEND_SQL, list(user_ids)))
    return {row.entity_id: row.spend for row in rows}


async def user_period_spend(database: SpendReader, user_ids: Sequence[str]) -> Mapping[str, float]:
    """What each user has spent this period on both sides together. Empty while this worker follows ``off``."""
    if not user_ids or not flush_decides_destination():
        return {}
    rows: Final = _ENTITY_SPEND.validate_python(await database.query_raw(USER_PERIOD_SPEND_SQL, list(user_ids)))
    return {row.entity_id: row.spend for row in rows}
