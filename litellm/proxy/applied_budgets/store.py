"""The stored ``use_applied_budgets`` state, and which live workers have caught up with it."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.proxy.applied_budgets.state import MigrationState, Mode, Phase
from litellm.proxy.db.proxy_worker_heartbeat import PROXY_WORKER_LIVENESS_WINDOW_SECONDS

FOLLOW_INTERVAL_SECONDS: Final = 10

LOAD_STATE_SQL: Final = """
SELECT mode, phase, cursor, run FROM "LiteLLM_AppliedBudgetMigration" WHERE id = 'applied_budgets'
"""

# The run and phase guard makes a stale writer change nothing, so two admins or two jobs cannot both move the state.
SAVE_STATE_SQL: Final = """
INSERT INTO "LiteLLM_AppliedBudgetMigration" AS stored (id, mode, phase, cursor, run, updated_at)
VALUES ('applied_budgets', $1, $2, $3::text, $4::int, NOW() AT TIME ZONE 'UTC')
ON CONFLICT (id) DO UPDATE SET
    mode = EXCLUDED.mode, phase = EXCLUDED.phase, cursor = EXCLUDED.cursor, run = EXCLUDED.run,
    updated_at = EXCLUDED.updated_at
WHERE stored.run = $5::int AND stored.phase = $6
"""

REPORT_STATE_SQL: Final = """
UPDATE "LiteLLM_ProxyWorkerHeartbeat" SET applied_budgets_state = $2 WHERE worker_id = $1
"""

WORKERS_BEHIND_SQL: Final = """
SELECT COUNT(*) FILTER (WHERE applied_budgets_state IS DISTINCT FROM $1::text)::int AS behind,
    COUNT(*)::int AS live
FROM "LiteLLM_ProxyWorkerHeartbeat"
WHERE last_heartbeat_at > NOW() - make_interval(secs => $2::int)
"""


class StateDatabase(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> object: ...

    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


class _StateRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: Mode
    phase: Phase
    cursor: str | None
    run: int


class WorkerCount(BaseModel):
    model_config = ConfigDict(frozen=True)

    behind: int
    live: int


_STATE_ROWS: Final[TypeAdapter[Sequence[_StateRow]]] = TypeAdapter(Sequence[_StateRow])
_WORKER_COUNTS: Final[TypeAdapter[Sequence[WorkerCount]]] = TypeAdapter(Sequence[WorkerCount])


def reported_state(state: MigrationState) -> str:
    return f"{state.run}:{state.mode}:{state.phase}"


async def load_state(database: StateDatabase) -> MigrationState:
    rows: Final = _STATE_ROWS.validate_python(await database.query_raw(LOAD_STATE_SQL))
    if not rows:
        return MigrationState()
    row: Final = rows[0]
    return MigrationState(mode=row.mode, phase=row.phase, cursor=row.cursor, run=row.run)


@dataclass(slots=True)
class _Followed:
    state: MigrationState


_FOLLOWED: Final = _Followed(MigrationState())


def followed_state() -> MigrationState:
    """The state this worker last read and reports, which the migration job waits for before each step."""
    return _FOLLOWED.state


async def follow_state(database: StateDatabase) -> MigrationState:
    _FOLLOWED.state = await load_state(database)
    return _FOLLOWED.state


class StateClient(Protocol):
    @property
    def db(self) -> StateDatabase: ...


async def follow_and_report(client: StateClient, worker_id: str) -> None:
    """Reports only what this worker already acts on, so a failed read leaves it counted as behind."""
    try:
        _ = await report_state(client.db, worker_id, await follow_state(client.db))
    except Exception as follow_err:  # noqa: BLE001  # a failed read must never take down the worker
        verbose_proxy_logger.warning("applied budgets: this worker could not read the migration state: %s", follow_err)


async def save_state(database: StateDatabase, *, expected: MigrationState, new: MigrationState) -> bool:
    """Whether ``new`` was stored. False means the stored state had already moved on from ``expected``."""
    changed: Final = await database.execute_raw(
        SAVE_STATE_SQL, new.mode, new.phase, new.cursor, new.run, expected.run, expected.phase
    )
    return changed == 1


async def report_state(database: StateDatabase, worker_id: str, state: MigrationState) -> bool:
    """Whether this worker's report was recorded. False means it has no heartbeat row yet, so report again."""
    return await database.execute_raw(REPORT_STATE_SQL, worker_id, reported_state(state)) == 1


async def worker_counts(database: StateDatabase, state: MigrationState) -> WorkerCount:
    return _WORKER_COUNTS.validate_python(
        await database.query_raw(WORKERS_BEHIND_SQL, reported_state(state), PROXY_WORKER_LIVENESS_WINDOW_SECONDS)
    )[0]


async def every_worker_follows(database: StateDatabase, state: MigrationState) -> bool:
    """Whether every live worker acts on ``state``. A worker on a release without this column never does."""
    counts: Final = await worker_counts(database, state)
    return counts.live > 0 and counts.behind == 0
