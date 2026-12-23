"""The background job that carries budgets between entity rows and applied budgets, one small batch at a time.

Each batch and the cursor that records it commit together, so a crash leaves either the whole batch or none of it.
A phase starts only once every live worker reports the stored state, so no worker still reads the side a batch
empties.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from typing import Final, Literal, Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString

from litellm.proxy.applied_budgets.entities import MIGRATED, EntitySpec
from litellm.proxy.applied_budgets.state import advance
from litellm.proxy.applied_budgets.statements import apply_limits, batch_after, move_spend, return_spend
from litellm.proxy.applied_budgets.store import StateDatabase, every_worker_follows, load_state, save_state
from litellm.proxy.applied_budgets.windows import move_window_spend, return_window_spend
from litellm.proxy.db.db_span import db_span

JOB_INTERVAL_SECONDS: Final = 10
BATCH_SIZE: Final = 500
BATCHES_PER_RUN: Final = 20

StepResult: TypeAlias = Literal["idle", "waiting_for_workers", "busy", "moved", "phase_done"]

# Skipping a locked row lets only one job at a time work on a batch.
_CLAIM_STATE_SQL: Final[LiteralString] = """
SELECT mode, phase, cursor, run FROM "LiteLLM_AppliedBudgetMigration" WHERE id = 'applied_budgets'
FOR UPDATE SKIP LOCKED
"""


class JobDatabase(StateDatabase, Protocol):
    def tx(self) -> AbstractAsyncContextManager[StateDatabase]: ...


class _Claim(BaseModel):
    model_config = ConfigDict(frozen=True)

    run: int
    phase: str
    cursor: str | None


_KEY_ROWS: Final[TypeAdapter[Sequence[Mapping[str, str]]]] = TypeAdapter(Sequence[Mapping[str, str]])
_CLAIMS: Final[TypeAdapter[Sequence[_Claim]]] = TypeAdapter(Sequence[_Claim])

_PHASE_SQL: Final[Mapping[tuple[str, str], tuple[Callable[[EntitySpec], LiteralString], ...]]] = {
    ("on", "copying_limits"): (apply_limits,),
    ("on", "moving_spend"): (apply_limits, move_spend),
    ("rolled_back", "copying_back"): (return_spend,),
}


async def run_step(database: JobDatabase) -> StepResult:
    """Carries one batch of the current phase, or ends the phase once no entity of any type is left."""
    state: Final = await load_state(database)
    statements: Final = _PHASE_SQL.get((state.mode, state.phase))
    if statements is None:
        return "idle"
    if not await every_worker_follows(database, state):
        return "waiting_for_workers"
    at: Final = _Cursor.parse(state.cursor)
    async with database.tx() as transaction:
        claims: Final = _CLAIMS.validate_python(await transaction.query_raw(_CLAIM_STATE_SQL))
        if not claims or (claims[0].run, claims[0].phase, claims[0].cursor) != (state.run, state.phase, state.cursor):
            return "busy"
        if at.spec is None:
            _ = await save_state(transaction, expected=state, new=advance(state))
            return "phase_done"
        spec: Final = at.spec
        rows: Final = _KEY_ROWS.validate_python(
            await transaction.query_raw(batch_after(spec), BATCH_SIZE, *(at.after or (None,) * len(spec.keys)))
        )
        if not rows:
            _ = await save_state(transaction, expected=state, new=replace(state, cursor=at.next_type()))
            return "moved"
        key_arrays: Final = [[row[key] for row in rows] for key in spec.keys]
        async with db_span("applied_budget_migration_batch", "LiteLLM_AppliedBudget"):
            for statement in statements:
                if statement is not move_spend or not spec.spend_stays_on_row:
                    _ = await transaction.execute_raw(statement(spec), *key_arrays)
            if state.phase == "moving_spend":
                await move_window_spend(transaction, spec, key_arrays)
            elif state.phase == "copying_back":
                await return_window_spend(transaction, spec, key_arrays)
        last: Final = tuple(rows[-1][key] for key in spec.keys)
        _ = await save_state(transaction, expected=state, new=replace(state, cursor=at.after_keys(last)))
        return "moved"


async def run_migration(database: JobDatabase) -> StepResult:
    """Runs batches until the job has to wait or has done its share for this run."""
    result: StepResult = "idle"  # rebind-ok: the last step's result
    for _ in range(BATCHES_PER_RUN):
        result = await run_step(database)
        if result != "moved":
            break
    return result


@dataclass(frozen=True, slots=True)
class _Cursor:
    """Where the phase stands: the entity type being carried and the last primary key carried. A phase that has not
    started has no cursor, and ``spec`` is None once every type is done."""

    spec: EntitySpec | None
    after: tuple[str, ...] | None = None

    @staticmethod
    def parse(cursor: str | None) -> "_Cursor":
        if cursor is None:
            return _Cursor(MIGRATED[0])
        kind, _, keys = cursor.partition(":")
        spec: Final = next((spec for spec in MIGRATED if spec.entity_type == kind), None)
        return _Cursor(spec, tuple(_KEYS.validate_json(keys)) if keys else None)

    def after_keys(self, keys: tuple[str, ...]) -> str:
        return f"{self.spec.entity_type if self.spec else _DONE}:{json.dumps(keys)}"

    def next_type(self) -> str:
        later: Final = MIGRATED[MIGRATED.index(self.spec) + 1 :] if self.spec else ()
        return f"{later[0].entity_type if later else _DONE}:"


_DONE: Final = "done"
_KEYS: Final[TypeAdapter[Sequence[str]]] = TypeAdapter(Sequence[str])
