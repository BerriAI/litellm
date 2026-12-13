"""
The spend ledger worker: rolls the ledger rows past the watermark up into every rollup table, one window per
transaction, so every rollup table is complete through the same watermark.
"""

import dataclasses
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger
from litellm.accounting.application import AppliedDeliveries, apply_deliveries
from litellm.accounting.delivery_projection import entity_transactions
from litellm.proxy.db.destructive_migrations import destructive_migration_runner, is_conflict_key_mismatch
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.spend_tracking.customer_budget_alerts import CustomerBudgetAlerting
from litellm.repositories.accounting_delivery_repository import (
    DeliveryProjection,
    LedgerTransaction,
)
from litellm.repositories.spend_ledger_repository import (
    DeadLetter,
    LedgerWindowFailed,
    LedgerWindowState,
    SpendLedgerRepository,
    WatermarkLost,
)

if TYPE_CHECKING:
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.utils import PrismaClient, ProxyLogging

_RUN_SECONDS: Final = 5.0
_MAX_ATTEMPTS: Final = 5


@dataclass(frozen=True, slots=True)
class LedgerRun:
    state: LedgerWindowState
    rows: int = 0
    dead_lettered: tuple[int, ...] = ()


def _is_contention(error: Exception) -> bool:
    return PrismaDBExceptionHandler.is_lock_timeout_error(
        error
    ) or PrismaDBExceptionHandler.is_transaction_expired_error(error)


def _is_permanent_failure(error: Exception) -> bool:
    """A row whose own data failed fails the same way on every retry, while any other error is the database's and
    clears once it recovers."""
    if PrismaDBExceptionHandler.is_database_service_unavailable_error(error) or _is_contention(error):
        return False
    return isinstance(error, (ValueError, TypeError, KeyError)) or PrismaDBExceptionHandler.is_rejected_row_error(error)


def _after_failure(state: LedgerWindowState, failed: LedgerWindowFailed, error: BaseException) -> LedgerWindowState:
    if failed.rows > 1:
        return LedgerWindowState(limit=failed.rows // 2)
    repeated: Final = state.lone_seq == failed.first_seq
    return LedgerWindowState(
        limit=1,
        lone_seq=failed.first_seq,
        lone_failures=state.lone_failures + 1 if repeated else 1,
        error=type(error).__name__,
    )


async def _after_window_failed(
    state: LedgerWindowState, failed: LedgerWindowFailed, prisma_client: "PrismaClient"
) -> tuple[LedgerWindowState, bool]:
    """The next window state, and whether to retry now rather than on the next flush."""
    error: Final = failed.__cause__ or failed
    if not isinstance(error, Exception):
        return state, False
    if is_conflict_key_mismatch(error):
        _ = await destructive_migration_runner.refresh(prisma_client)
    verbose_proxy_logger.warning("Spend ledger window of %d rows will retry after %r", failed.rows, error)
    if _is_permanent_failure(error):
        return _after_failure(state, failed, error), failed.rows > 1
    if _is_contention(error):
        return LedgerWindowState(limit=max(1, failed.rows // 2)), False
    return state, False


async def _roll_up_window(
    writer: "DBSpendUpdateWriter",
    prisma_client: "PrismaClient",
    proxy_logging_obj: "ProxyLogging",
    repository: SpendLedgerRepository,
    run: LedgerRun,
) -> tuple[LedgerRun, bool]:
    """The run after one more window, and whether another window should follow in this flush."""
    state: Final = run.state
    window_size: Final = int(os.environ.get("LITELLM_SPEND_LEDGER_WINDOW_SIZE", "5000"))
    limit: Final = min(state.limit or window_size, window_size)

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> AppliedDeliveries:
        return await apply_deliveries(
            transaction, deliveries, prisma_client=prisma_client, writer=writer, proxy_logging_obj=proxy_logging_obj
        )

    given_up: Final = (
        DeadLetter(seq=state.lone_seq, error=state.error)
        if state.lone_seq is not None and state.lone_failures >= _MAX_ATTEMPTS
        else None
    )
    try:
        window: Final = await repository.roll_up(apply, limit=limit, dead_letter=given_up)
    except WatermarkLost:
        return run, False
    except LedgerWindowFailed as failed:
        failed_state, retry_now = await _after_window_failed(state, failed, prisma_client)
        return dataclasses.replace(run, state=failed_state), retry_now
    if window is None:
        return run, False
    if window.applied is not None:
        await writer.invalidate_accounting_entities(window.applied.contributions, proxy_logging_obj)
        await CustomerBudgetAlerting.detect_committed_batch(
            entity_transactions(window.applied.contributions),
            prisma_client,
            proxy_logging_obj.internal_usage_cache.dual_cache,
            windows=window.applied.windows,
        )
    grown: Final = LedgerWindowState(limit=min(window_size, limit * 2))
    total: Final = LedgerRun(grown, run.rows + window.rows, (*run.dead_lettered, *window.dead_lettered))
    return total, window.rows >= limit


async def roll_up_spend_ledger(
    writer: "DBSpendUpdateWriter",
    prisma_client: "PrismaClient",
    proxy_logging_obj: "ProxyLogging",
    repository: SpendLedgerRepository,
    state: LedgerWindowState,
) -> LedgerRun:
    """Rolls up windows until the ledger is drained, a window fails, or the run's time is spent. A window that
    fails on its rows' own data is halved on the spot until the failing row stands alone. That row is retried
    once per flush and dead-lettered after it has failed alone ``_MAX_ATTEMPTS`` times. The returned state sizes
    the next flush's first window."""
    run = LedgerRun(state=state)  # rebind-ok: totals over the windows this flush committed
    more = True  # rebind-ok: each window says whether another follows
    deadline: Final = time.monotonic() + _RUN_SECONDS
    while more and time.monotonic() < deadline:
        run, more = await _roll_up_window(writer, prisma_client, proxy_logging_obj, repository, run)
    return run
