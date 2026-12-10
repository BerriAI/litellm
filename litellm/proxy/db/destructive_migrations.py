"""Runs destructive migrations once every live worker has shipped the same newest migration for the
quiet window, and tells this worker which unique key ``LiteLLM_DailyTeamSpend`` has until then.

A destructive migration is a SQL file in ``litellm_proxy_extras/destructive_migrations``. It holds the
destructive half of an expand and contract schema change, which cannot be a Prisma migration because
those run while pods of the previous release still serve. A file runs once and its name is then
recorded in ``LiteLLM_DestructiveMigration``.

Every worker writes the name of the newest migration its build ships into its heartbeat row,
together with the last time it saw a live worker reporting any other one. A worker that
predates the column reports none, which counts as another one. A trigger on the heartbeat table
restarts that clock on every row reporting another one whenever a worker registers, so a worker
that comes and goes between two heartbeats is still seen. A file is run only
when every live row carries this build's newest migration and none of them saw another within the
quiet window. A worker reads that without any lock first, and only once it holds takes the advisory
lock and locks the heartbeat table to check again and run the file, so another worker cannot register
in between and nothing is locked while the fleet is still waiting.

Request handling never queries for this. Writers read ``defaulted_key_columns`` from memory,
which the heartbeat job refreshes, and a writer whose statement fails refreshes it once
before retrying.
"""

from __future__ import annotations

import importlib
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.proxy_worker_heartbeat import PROXY_WORKER_LIVENESS_WINDOW_SECONDS, SHIPPED_NEWEST_MIGRATION
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

DESTRUCTIVE_MIGRATION_ADVISORY_LOCK_KEY: Final = 7_265_114_001
DEFAULT_QUIET_SECONDS: Final = 3600
DESTRUCTIVE_MIGRATION_TRANSACTION_TIMEOUT: Final = timedelta(minutes=10)
FAILED_STEP_RETRY_SECONDS: Final = 3600
WIDE_TEAM_SPEND_KEY_COLUMNS: Final = ("user_id", "ai_tool")

APPLIED_SQL: Final = 'SELECT migration_name FROM "LiteLLM_DestructiveMigration"'
RECORD_SQL: Final = 'INSERT INTO "LiteLLM_DestructiveMigration" (migration_name) VALUES ($1) ON CONFLICT DO NOTHING'
WIDE_TEAM_SPEND_KEY_SQL: Final = """
SELECT 1 FROM pg_indexes
WHERE schemaname = current_schema() AND indexname = 'LiteLLM_DailyTeamSpend_dimensions_key'
"""

CENSUS_SQL: Final = """
SELECT
    COUNT(*) FILTER (WHERE newest_migration IS DISTINCT FROM $1::text)::int AS other_workers,
    COUNT(*) FILTER (
        WHERE newest_migration = $1::text
            AND COALESCE(newest_migration_stable_since, NOW()) > NOW() - make_interval(secs => $2::int)
    )::int AS unsettled_workers,
    COUNT(*) FILTER (WHERE newest_migration = $1::text)::int AS same_workers
FROM "LiteLLM_ProxyWorkerHeartbeat"
WHERE last_heartbeat_at > NOW() - make_interval(secs => $3::int)
"""


class _QueryRaw(Protocol):
    async def __call__(self, query: str, *args: object) -> object: ...


class _Census(TypedDict):
    other_workers: ReadOnly[int]
    unsettled_workers: ReadOnly[int]
    same_workers: ReadOnly[int]


class _LockRow(TypedDict):
    locked: ReadOnly[bool]


class _AppliedRow(TypedDict):
    migration_name: ReadOnly[str]


@dataclass(frozen=True, slots=True)
class DestructiveMigration:
    name: str
    statements: tuple[str, ...]


_CENSUS_ROWS: Final = TypeAdapter(tuple[_Census, ...])
_LOCK_ROWS: Final = TypeAdapter(tuple[_LockRow, ...])
_APPLIED_ROWS: Final = TypeAdapter(tuple[_AppliedRow, ...])
_ROWS: Final = TypeAdapter(tuple[object, ...])
_SHIPPED_READER_NAME: Final = "shipped_destructive_migrations"
_SHIPPED_READER: Final = TypeAdapter[Callable[[], object]](Callable[[], object])
_SHIPPED: Final = TypeAdapter(tuple[tuple[str, tuple[str, ...]], ...])


def _shipped_destructive_migrations() -> tuple[DestructiveMigration, ...]:
    try:
        module: Final = importlib.import_module("litellm_proxy_extras.destructive_migrations")
    except ImportError:
        return ()
    read: Final = _SHIPPED_READER.validate_python(getattr(module, _SHIPPED_READER_NAME))
    return tuple(DestructiveMigration(name, statements) for name, statements in _SHIPPED.validate_python(read()))


DESTRUCTIVE_MIGRATIONS: Final = _shipped_destructive_migrations()


def quiet_seconds() -> int:
    configured: Final = int(os.getenv("LITELLM_DESTRUCTIVE_MIGRATION_QUIET_SECONDS", str(DEFAULT_QUIET_SECONDS)))
    return max(configured, PROXY_WORKER_LIVENESS_WINDOW_SECONDS)


def destructive_migrations_enabled() -> bool:
    return os.getenv("LITELLM_DISABLE_DESTRUCTIVE_MIGRATIONS", "").lower() not in ("1", "true")


def is_conflict_key_mismatch(error: Exception) -> bool:
    """True when Postgres rejected an upsert before writing because its conflict target matches no unique index."""
    return "no unique or exclusion constraint matching the ON CONFLICT specification" in str(error)


class DestructiveMigrationRunner:
    def __init__(
        self,
        migrations: tuple[DestructiveMigration, ...] = DESTRUCTIVE_MIGRATIONS,
        retry_after_failure_seconds: float = FAILED_STEP_RETRY_SECONDS,
    ) -> None:
        self.migrations: Final = migrations
        self.retry_after_failure_seconds: Final = retry_after_failure_seconds
        self._pending: tuple[DestructiveMigration, ...] = ()
        self._wide_team_spend_key = False
        self._finished = False
        self._retry_not_before = 0.0

    def defaulted_key_columns(self, table_name: str) -> tuple[str, ...]:
        """Extra conflict columns a daily spend upsert must name while an older release's wider key is in place."""
        wide: Final = table_name == "LiteLLM_DailyTeamSpend" and self._wide_team_spend_key
        return WIDE_TEAM_SPEND_KEY_COLUMNS if wide else ()

    async def refresh(self, prisma_client: PrismaClient) -> tuple[DestructiveMigration, ...]:
        """Re-read which files have not run, until all have. Keeps the last known answer if the database cannot say."""
        if self._finished:
            return self._pending
        try:
            db: Final = prisma_client.db
            primary: Final = db.writer if isinstance(db, RoutingPrismaWrapper) else db
            async with db_span("read_destructive_migrations", None):
                self._pending = await self._not_applied(primary.query_raw)
                self._wide_team_spend_key = bool(
                    _ROWS.validate_python(await primary.query_raw(WIDE_TEAM_SPEND_KEY_SQL))
                )
            self._finished = not self._pending and not self._wide_team_spend_key
        except Exception as refresh_err:  # noqa: BLE001  # a failed read must never take down the worker
            verbose_proxy_logger.warning("Could not read pending destructive migrations: %s", refresh_err)
        return self._pending

    async def _not_applied(self, query_raw: _QueryRaw) -> tuple[DestructiveMigration, ...]:
        if not self.migrations:
            return ()
        applied: Final = frozenset(
            [row["migration_name"] for row in _APPLIED_ROWS.validate_python(await query_raw(APPLIED_SQL))]
        )
        return tuple(migration for migration in self.migrations if migration.name not in applied)

    async def refresh_after_key_mismatch(self, error: Exception, prisma_client: PrismaClient) -> None:
        if is_conflict_key_mismatch(error):
            _ = await self.refresh(prisma_client)

    async def tick(self, prisma_client: PrismaClient) -> None:
        """Refresh, run whatever is now safe, and refresh again if anything ran.

        A file that fails holds its locks until it rolls back, so this worker waits before trying it again.
        """
        if not await self.refresh(prisma_client) or not destructive_migrations_enabled():
            return
        if time.monotonic() < self._retry_not_before:
            return
        try:
            if await self._apply_next_if_safe(prisma_client):
                _ = await self.refresh(prisma_client)
        except Exception as apply_err:  # noqa: BLE001  # the file stays pending and is retried after the backoff
            self._retry_not_before = time.monotonic() + self.retry_after_failure_seconds
            verbose_proxy_logger.warning(
                "Destructive migration failed and will be retried in %ds: %s",
                self.retry_after_failure_seconds,
                apply_err,
            )

    async def _apply_next_if_safe(self, prisma_client: PrismaClient) -> bool:
        """Run the first pending file if the census allows it. One file per tick keeps each lock short."""
        db: Final = prisma_client.db
        primary: Final = db.writer if isinstance(db, RoutingPrismaWrapper) else db
        if not await _settled(primary.query_raw, ", ".join(migration.name for migration in self._pending)):
            return False
        async with primary.tx(timeout=DESTRUCTIVE_MIGRATION_TRANSACTION_TIMEOUT) as transaction:
            lock: Final = _LOCK_ROWS.validate_python(
                await transaction.query_raw(
                    "SELECT pg_try_advisory_xact_lock($1::bigint) AS locked", DESTRUCTIVE_MIGRATION_ADVISORY_LOCK_KEY
                )
            )
            if not lock[0]["locked"]:
                return False
            _ = await transaction.execute_raw("SET LOCAL lock_timeout = '10s'")
            _ = await transaction.execute_raw('LOCK TABLE "LiteLLM_ProxyWorkerHeartbeat" IN SHARE ROW EXCLUSIVE MODE')
            async with db_span("read_destructive_migrations", None):
                still_pending: Final = await self._not_applied(transaction.query_raw)
            if still_pending:
                return await _apply_if_settled(transaction, still_pending[0])
        return False


async def _settled(query_raw: _QueryRaw, waiting_steps: str) -> bool:
    quiet: Final = quiet_seconds()
    census: Final = _CENSUS_ROWS.validate_python(
        await query_raw(CENSUS_SQL, SHIPPED_NEWEST_MIGRATION, quiet, PROXY_WORKER_LIVENESS_WINDOW_SECONDS)
    )[0]
    if census["other_workers"] == 0 and census["unsettled_workers"] == 0 and census["same_workers"] > 0:
        return True
    verbose_proxy_logger.warning(
        "Destructive migration %s is waiting: %d live workers report another newest migration, %d of the %d workers "
        "on %s saw another one in the last %ds",
        waiting_steps,
        census["other_workers"],
        census["unsettled_workers"],
        census["same_workers"],
        SHIPPED_NEWEST_MIGRATION,
        quiet,
    )
    return False


async def _apply_if_settled(transaction: PrismaTransaction, migration: DestructiveMigration) -> bool:
    if not await _settled(transaction.query_raw, migration.name):
        return False
    started: Final = time.perf_counter()
    async with db_span("apply_destructive_migration", None):
        for statement in migration.statements:
            _ = await transaction.execute_raw(statement)
        _ = await transaction.execute_raw(RECORD_SQL, migration.name)
    verbose_proxy_logger.warning(
        "Applied destructive migration %s in %.1f ms", migration.name, (time.perf_counter() - started) * 1000
    )
    return True


destructive_migration_runner: Final = DestructiveMigrationRunner()
