"""The background job that carries budgets between entity rows and applied budgets, one small batch at a time.

Each batch and the cursor that records it commit together, so a crash leaves either the whole batch or none of it.
A phase starts only once every live worker reports the stored state, so no worker still reads the side a batch
empties.
"""

from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from typing import Final, Literal, Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString

from litellm.proxy.applied_budgets.limits import APPLY_USER_LIMITS_SQL
from litellm.proxy.applied_budgets.state import MigrationState, advance
from litellm.proxy.applied_budgets.store import StateDatabase, every_worker_follows, load_state, save_state

JOB_INTERVAL_SECONDS: Final = 10
BATCH_SIZE: Final = 500
BATCHES_PER_RUN: Final = 20

StepResult: TypeAlias = Literal["idle", "waiting_for_workers", "busy", "moved", "phase_done"]

# Skipping a locked row lets only one job at a time work on a batch.
_CLAIM_STATE_SQL: Final[LiteralString] = """
SELECT mode, phase, cursor, run FROM "LiteLLM_AppliedBudgetMigration" WHERE id = 'applied_budgets'
FOR UPDATE SKIP LOCKED
"""

_USER_BATCH_SQL: Final[LiteralString] = """
SELECT user_id FROM "LiteLLM_UserTable"
WHERE $1::text IS NULL OR user_id COLLATE "C" > $1::text
ORDER BY user_id COLLATE "C"
LIMIT $2::int
"""

# The amounts come from the locked rows, never from a second read, so a cost that lands meanwhile is not lost.
_MOVE_USER_SPEND_SQL: Final[LiteralString] = """
WITH batch AS (
    SELECT u.user_id, u.spend
    FROM "LiteLLM_UserTable" AS u
    WHERE u.user_id = ANY($1::text[])
    ORDER BY u.user_id
    FOR UPDATE OF u
), moved AS (
    UPDATE "LiteLLM_AppliedBudget" AS a
    SET spend = a.spend + batch.spend
    FROM batch
    WHERE batch.spend <> 0 AND a.entity_type = 'user' AND a.entity_id = batch.user_id
        AND a.budget_id = 'applied-own:user:' || batch.user_id
    RETURNING a.entity_id
)
UPDATE "LiteLLM_UserTable" AS u SET spend = 0 FROM moved WHERE u.user_id = moved.entity_id
"""

_RETURN_USER_SPEND_SQL: Final[LiteralString] = """
WITH batch AS (
    SELECT a.id, a.entity_id, a.unrecorded_total_spend,
        a.budget_id = 'applied-own:user:' || a.entity_id AS own,
        CASE WHEN a.budget_id = 'applied-own:user:' || a.entity_id THEN a.spend ELSE 0 END AS spend
    FROM "LiteLLM_AppliedBudget" AS a
    WHERE a.entity_type = 'user' AND a.entity_id = ANY($1::text[])
    ORDER BY a.id
    FOR UPDATE OF a
), returned AS (
    UPDATE "LiteLLM_UserTable" AS u
    SET spend = u.spend + totals.spend, total_spend = u.total_spend + totals.unrecorded
    FROM (
        SELECT entity_id, SUM(spend) AS spend, SUM(unrecorded_total_spend) AS unrecorded FROM batch GROUP BY entity_id
    ) AS totals
    WHERE u.user_id = totals.entity_id
    RETURNING u.user_id
)
UPDATE "LiteLLM_AppliedBudget" AS a
SET spend = CASE WHEN batch.own THEN 0 ELSE a.spend END, unrecorded_total_spend = 0,
    is_out_of_sync_with_legacy = FALSE
FROM batch
JOIN returned ON returned.user_id = batch.entity_id
WHERE a.id = batch.id
"""


class JobDatabase(StateDatabase, Protocol):
    def tx(self) -> AbstractAsyncContextManager[StateDatabase]: ...


class _UserId(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str


class _Claim(BaseModel):
    model_config = ConfigDict(frozen=True)

    run: int
    phase: str
    cursor: str | None


_USER_IDS: Final[TypeAdapter[Sequence[_UserId]]] = TypeAdapter(Sequence[_UserId])
_CLAIMS: Final[TypeAdapter[Sequence[_Claim]]] = TypeAdapter(Sequence[_Claim])

_BATCH_SQL: Final[Mapping[tuple[str, str], tuple[LiteralString, ...]]] = {
    ("on", "copying_limits"): (APPLY_USER_LIMITS_SQL,),
    ("on", "moving_spend"): (APPLY_USER_LIMITS_SQL, _MOVE_USER_SPEND_SQL),
    ("rolled_back", "copying_back"): (_RETURN_USER_SPEND_SQL,),
}


async def run_step(database: JobDatabase) -> StepResult:
    """Carries one batch of the current phase, or ends the phase once no entity is left."""
    state: Final = await load_state(database)
    statements: Final = _BATCH_SQL.get((state.mode, state.phase))
    if statements is None:
        return "idle"
    if not await every_worker_follows(database, state):
        return "waiting_for_workers"
    async with database.tx() as transaction:
        claims: Final = _CLAIMS.validate_python(await transaction.query_raw(_CLAIM_STATE_SQL))
        if not claims or (claims[0].run, claims[0].phase, claims[0].cursor) != (state.run, state.phase, state.cursor):
            return "busy"
        user_ids: Final = [
            row.user_id
            for row in _USER_IDS.validate_python(
                await transaction.query_raw(_USER_BATCH_SQL, _cursor_user(state), BATCH_SIZE)
            )
        ]
        if not user_ids:
            _ = await save_state(transaction, expected=state, new=advance(state))
            return "phase_done"
        for statement in statements:
            _ = await transaction.execute_raw(statement, user_ids)
        _ = await save_state(transaction, expected=state, new=replace(state, cursor=f"user:{user_ids[-1]}"))
        return "moved"


async def run_migration(database: JobDatabase) -> StepResult:
    """Runs batches until the job has to wait or has done its share for this run."""
    result: StepResult = "idle"  # rebind-ok: the last step's result
    for _ in range(BATCHES_PER_RUN):
        result = await run_step(database)
        if result != "moved":
            break
    return result


def _cursor_user(state: MigrationState) -> str | None:
    return None if state.cursor is None else state.cursor.removeprefix("user:")
