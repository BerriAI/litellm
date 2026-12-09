"""Applies contract steps once every live worker has shipped the same newest migration for the
quiet window, and tells this worker which ones are still pending.

Every worker writes the number of the newest migration its build ships into its heartbeat row,
together with the last time it saw a live worker reporting any other number. A worker that
predates the column reports no number, which counts as another number. A step is applied only
when every live row carries this build's number and none of them saw another number within the
quiet window. A worker reads that without any lock first, and only once it holds takes the advisory
lock and locks the heartbeat table to check again and run the DDL, so another worker cannot register
in between and nothing is locked while the fleet is still waiting.

Request handling never queries for this. Writers read ``contract_pending`` from memory,
which the heartbeat job refreshes, and a writer whose statement fails refreshes it once
before retrying.
"""

from __future__ import annotations

import os
import time
from datetime import timedelta
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter
from typing_extensions import LiteralString, ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.deferred_contract_steps import (
    CONTRACT_STEPS,
    RESTORE_DAILY_TEAM_SPEND_KEY,
    WIDE_TEAM_SPEND_KEY_COLUMNS,
    ContractStep,
)
from litellm.proxy.db.proxy_worker_heartbeat import PROXY_WORKER_LIVENESS_WINDOW_SECONDS, SHIPPED_MIGRATION_NUMBER
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

CONTRACT_ADVISORY_LOCK_KEY: Final = 7_265_114_001
DEFAULT_QUIET_SECONDS: Final = 86_400
CONTRACT_TRANSACTION_TIMEOUT: Final = timedelta(minutes=10)
FAILED_STEP_RETRY_SECONDS: Final = 3600

CENSUS_SQL: Final = """
SELECT
    COUNT(*) FILTER (WHERE migration_number IS DISTINCT FROM $1::int)::int AS other_workers,
    COUNT(*) FILTER (
        WHERE migration_number = $1::int
            AND COALESCE(migration_number_stable_since, NOW()) > NOW() - make_interval(secs => $2::int)
    )::int AS unsettled_workers,
    COUNT(*) FILTER (WHERE migration_number = $1::int)::int AS same_workers
FROM "LiteLLM_ProxyWorkerHeartbeat"
WHERE last_heartbeat_at > NOW() - make_interval(secs => $3::int)
"""


class _QueryRaw(Protocol):
    async def __call__(self, query: LiteralString, *args: object) -> object: ...


class _Census(TypedDict):
    other_workers: ReadOnly[int]
    unsettled_workers: ReadOnly[int]
    same_workers: ReadOnly[int]


class _LockRow(TypedDict):
    locked: ReadOnly[bool]


_CENSUS_ROWS: Final = TypeAdapter(tuple[_Census, ...])
_LOCK_ROWS: Final = TypeAdapter(tuple[_LockRow, ...])
_ROWS: Final = TypeAdapter(tuple[object, ...])


def quiet_seconds() -> int:
    configured: Final = int(os.getenv("LITELLM_CONTRACT_QUIET_SECONDS", str(DEFAULT_QUIET_SECONDS)))
    return max(configured, PROXY_WORKER_LIVENESS_WINDOW_SECONDS)


def automatic_contracts_enabled() -> bool:
    return os.getenv("LITELLM_DISABLE_AUTOMATIC_CONTRACT_MIGRATIONS", "").lower() not in ("1", "true")


def is_conflict_key_mismatch(error: Exception) -> bool:
    """True when Postgres rejected an upsert before writing because its conflict target matches no unique index."""
    return "no unique or exclusion constraint matching the ON CONFLICT specification" in str(error)


class DeferredContracts:
    def __init__(
        self,
        steps: tuple[ContractStep, ...] = CONTRACT_STEPS,
        retry_after_failure_seconds: float = FAILED_STEP_RETRY_SECONDS,
    ) -> None:
        self.steps: Final = steps
        self.retry_after_failure_seconds: Final = retry_after_failure_seconds
        self._pending: frozenset[str] = frozenset()
        self._finished = False
        self._retry_not_before = 0.0

    def contract_pending(self, name: str) -> bool:
        return name in self._pending

    def defaulted_key_columns(self, table_name: str) -> tuple[str, ...]:
        """Extra conflict columns a daily spend upsert must name while an older release's wider key is in place."""
        wide: Final = table_name == "LiteLLM_DailyTeamSpend" and self.contract_pending(RESTORE_DAILY_TEAM_SPEND_KEY)
        return WIDE_TEAM_SPEND_KEY_COLUMNS if wide else ()

    async def refresh(self, prisma_client: PrismaClient) -> frozenset[str]:
        """Re-read which steps are pending, until none are. Keeps the last known answer when the database cannot say."""
        if self._finished:
            return self._pending
        try:
            db: Final = prisma_client.db
            primary: Final = db.writer if isinstance(db, RoutingPrismaWrapper) else db
            async with db_span("probe_contract_steps", None):
                self._pending = frozenset(
                    [
                        step.name
                        for step in self.steps
                        if _ROWS.validate_python(await primary.query_raw(step.pending_sql))
                    ]
                )
            self._finished = not self._pending
        except Exception as refresh_err:  # noqa: BLE001  # a failed probe must never take down the worker
            verbose_proxy_logger.warning("Could not read pending contract steps: %s", refresh_err)
        return self._pending

    async def refresh_after_key_mismatch(self, error: Exception, prisma_client: PrismaClient) -> None:
        if is_conflict_key_mismatch(error):
            _ = await self.refresh(prisma_client)

    async def tick(self, prisma_client: PrismaClient) -> None:
        """Refresh, apply whatever is now safe, and refresh again if anything was applied.

        A step that fails holds its locks until it rolls back, so this worker waits before trying it again.
        """
        if not await self.refresh(prisma_client) or not automatic_contracts_enabled():
            return
        if time.monotonic() < self._retry_not_before:
            return
        try:
            if await self._apply_safe_steps(prisma_client):
                _ = await self.refresh(prisma_client)
        except Exception as apply_err:  # noqa: BLE001  # the step stays pending and is retried after the backoff
            self._retry_not_before = time.monotonic() + self.retry_after_failure_seconds
            verbose_proxy_logger.warning(
                "Contract step failed and will be retried in %ds: %s", self.retry_after_failure_seconds, apply_err
            )

    async def _apply_safe_steps(self, prisma_client: PrismaClient) -> bool:
        """Apply the first pending step if the census allows it. One step per tick keeps each lock short."""
        db: Final = prisma_client.db
        primary: Final = db.writer if isinstance(db, RoutingPrismaWrapper) else db
        if not await _settled(primary.query_raw, ", ".join(sorted(self._pending))):
            return False
        async with primary.tx(timeout=CONTRACT_TRANSACTION_TIMEOUT) as transaction:
            lock: Final = _LOCK_ROWS.validate_python(
                await transaction.query_raw(
                    "SELECT pg_try_advisory_xact_lock($1::bigint) AS locked", CONTRACT_ADVISORY_LOCK_KEY
                )
            )
            if not lock[0]["locked"]:
                return False
            _ = await transaction.execute_raw("SET LOCAL lock_timeout = '10s'")
            _ = await transaction.execute_raw('LOCK TABLE "LiteLLM_ProxyWorkerHeartbeat" IN SHARE ROW EXCLUSIVE MODE')
            for step in self.steps:
                async with db_span("probe_contract_steps", None):
                    still_pending = _ROWS.validate_python(await transaction.query_raw(step.pending_sql))
                if still_pending:
                    return await _apply_if_settled(transaction, step)
        return False


async def _settled(query_raw: _QueryRaw, waiting_steps: str) -> bool:
    quiet: Final = quiet_seconds()
    census: Final = _CENSUS_ROWS.validate_python(
        await query_raw(CENSUS_SQL, SHIPPED_MIGRATION_NUMBER, quiet, PROXY_WORKER_LIVENESS_WINDOW_SECONDS)
    )[0]
    if census["other_workers"] == 0 and census["unsettled_workers"] == 0 and census["same_workers"] > 0:
        return True
    verbose_proxy_logger.warning(
        "Contract step %s is waiting: %d live workers report another migration number, %d of %d workers "
        "on migration number %s saw another number in the last %ds",
        waiting_steps,
        census["other_workers"],
        census["unsettled_workers"],
        census["same_workers"],
        SHIPPED_MIGRATION_NUMBER,
        quiet,
    )
    return False


async def _apply_if_settled(transaction: PrismaTransaction, step: ContractStep) -> bool:
    if not await _settled(transaction.query_raw, step.name):
        return False
    started: Final = time.perf_counter()
    async with db_span("apply_contract_step", None):
        for statement in step.statements:
            _ = await transaction.execute_raw(statement)
    verbose_proxy_logger.warning(
        "Applied contract step %s in %.1f ms", step.name, (time.perf_counter() - started) * 1000
    )
    return True


deferred_contracts: Final = DeferredContracts()
