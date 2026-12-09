"""Applies contract steps once every live worker has been on this build's version for the
quiet window, and tells this worker which ones are still pending.

Every worker writes its version into its heartbeat row, together with the last time it saw
a live worker on any other version. A worker that predates the column reports no version,
which counts as another version. A step is applied only when every live row carries this
version and none of them saw another version within the quiet window. The heartbeat table
is locked for the check and the DDL, so another worker cannot register in between.

Request handling never queries for this. Writers read ``contract_pending`` from memory,
which the heartbeat job refreshes, and a writer whose statement fails refreshes it once
before retrying.
"""

from __future__ import annotations

import os
import time
from datetime import timedelta
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm._version import version as LITELLM_VERSION
from litellm.proxy.db.deferred_contract_steps import CONTRACT_STEPS, ContractStep
from litellm.proxy.db.proxy_worker_heartbeat import PROXY_WORKER_LIVENESS_WINDOW_SECONDS
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

CONTRACT_ADVISORY_LOCK_KEY: Final = 7_265_114_001
DEFAULT_QUIET_SECONDS: Final = 86_400
CONTRACT_TRANSACTION_TIMEOUT: Final = timedelta(minutes=10)

CENSUS_SQL: Final = """
SELECT
    COUNT(*) FILTER (WHERE litellm_version IS DISTINCT FROM $1)::int AS other_workers,
    COUNT(*) FILTER (
        WHERE litellm_version = $1
            AND COALESCE(version_stable_since, NOW()) > NOW() - make_interval(secs => $2::int)
    )::int AS unsettled_workers,
    COUNT(*) FILTER (WHERE litellm_version = $1)::int AS same_workers
FROM "LiteLLM_ProxyWorkerHeartbeat"
WHERE last_heartbeat_at > NOW() - make_interval(secs => $3::int)
"""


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


class DeferredContracts:
    def __init__(self, steps: tuple[ContractStep, ...] = CONTRACT_STEPS) -> None:
        self.steps: Final = steps
        self._pending: frozenset[str] = frozenset()
        self._finished = False

    def contract_pending(self, name: str) -> bool:
        return name in self._pending

    async def refresh(self, prisma_client: PrismaClient) -> frozenset[str]:
        """Re-read which steps are pending, until none are. Keeps the last known answer when the database cannot say."""
        if self._finished:
            return self._pending
        try:
            db: Final = prisma_client.db
            primary: Final = db.writer if isinstance(db, RoutingPrismaWrapper) else db
            self._pending = frozenset(
                [step.name for step in self.steps if _ROWS.validate_python(await primary.query_raw(step.pending_sql))]
            )
            self._finished = not self._pending
        except Exception as refresh_err:  # noqa: BLE001  # a failed probe must never take down the worker
            verbose_proxy_logger.warning("Could not read pending contract steps: %s", refresh_err)
        return self._pending

    async def tick(self, prisma_client: PrismaClient) -> None:
        """Refresh, apply whatever is now safe, and refresh again if anything was applied."""
        if not await self.refresh(prisma_client) or not automatic_contracts_enabled():
            return
        try:
            if await self._apply_safe_steps(prisma_client):
                _ = await self.refresh(prisma_client)
        except Exception as apply_err:  # noqa: BLE001  # the step stays pending and the next tick retries it
            verbose_proxy_logger.warning("Contract step failed and will be retried: %s", apply_err)

    async def _apply_safe_steps(self, prisma_client: PrismaClient) -> bool:
        db: Final = prisma_client.db
        primary: Final = db.writer if isinstance(db, RoutingPrismaWrapper) else db
        quiet: Final = quiet_seconds()
        applied = False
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
                if not _ROWS.validate_python(await transaction.query_raw(step.pending_sql)):
                    continue
                census = _CENSUS_ROWS.validate_python(
                    await transaction.query_raw(
                        CENSUS_SQL, LITELLM_VERSION, quiet, PROXY_WORKER_LIVENESS_WINDOW_SECONDS
                    )
                )[0]
                if census["other_workers"] > 0 or census["unsettled_workers"] > 0 or census["same_workers"] == 0:
                    verbose_proxy_logger.warning(
                        "Contract step %s is waiting: %d live workers on another version, %d of %d workers on %s "
                        "saw another version in the last %ds",
                        step.name,
                        census["other_workers"],
                        census["unsettled_workers"],
                        census["same_workers"],
                        LITELLM_VERSION,
                        quiet,
                    )
                    break
                started = time.perf_counter()
                for statement in step.statements:
                    _ = await transaction.execute_raw(statement)
                verbose_proxy_logger.warning(
                    "Applied contract step %s in %.1f ms", step.name, (time.perf_counter() - started) * 1000
                )
                applied = True
        return applied


deferred_contracts: Final = DeferredContracts()
