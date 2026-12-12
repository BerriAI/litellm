import asyncio
import os
import time
from datetime import timedelta
from functools import partial
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    Protocol,
    cast,  # noqa: TID251  # generated Prisma transaction signatures cannot express the borrowed transaction protocol
)

from litellm._logging import verbose_proxy_logger
from litellm.accounting.application import AppliedDeliveries, apply_deliveries
from litellm.accounting.delivery_projection import entity_transactions, project_deliveries
from litellm.accounting.metrics import record_backlog, record_deferred, record_storage
from litellm.constants import DEFAULT_CRON_JOB_LOCK_TTL_SECONDS, SPEND_ROLLUP_LOCK_TIMEOUT_MS
from litellm.proxy.db.db_spend_update_writer import charged_team_ids
from litellm.proxy.db.destructive_migrations import destructive_migration_runner, is_conflict_key_mismatch
from litellm.proxy.spend_tracking.customer_budget_alerts import CustomerBudgetAlerting
from litellm.repositories.accounting_delivery_repository import (
    AccountingDeliveryRepository,
    DeliveryBatchResult,
    DeliveryProjection,
    DrainLock,
    LedgerDatabase,
    LedgerTransaction,
)
from litellm.secret_managers.main import str_to_bool
from litellm.types.integrations.slack_alerting import AlertType

if TYPE_CHECKING:
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.utils import PrismaClient, ProxyLogging


class _AccountingAlerts(Protocol):
    async def alerting_handler(
        self, message: str, level: Literal["Low", "Medium", "High"], alert_type: AlertType
    ) -> None: ...


_JOB: Final = "accounting_delivery"
_NO_WAIT_LOCK_TIMEOUT_MS: Final = min(100, SPEND_ROLLUP_LOCK_TIMEOUT_MS)


def _filled(result: DeliveryBatchResult[object], batch_size: int) -> bool:
    return result.applied + len(result.parked) >= batch_size


def _progressed(result: DeliveryBatchResult[object]) -> bool:
    return bool(result.applied or result.failed)


def _locked_teams(delivery: DeliveryProjection) -> tuple[str, ...]:
    return charged_team_ids(entity_transactions(project_deliveries((delivery,))))


async def _recheck_team_spend_key(failures: tuple[Exception, ...], prisma_client: "PrismaClient") -> None:
    if any(is_conflict_key_mismatch(apply_error) for apply_error in failures):
        _ = await destructive_migration_runner.refresh(prisma_client)


def _applies_deliveries() -> bool:
    return str_to_bool(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_ENABLED")) is not False


def _drain_seconds() -> float:
    """The longest one flush applies deliveries for, kept under the drain lock's expiry so the flush ends first."""
    return min(
        float(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_DRAIN_TIMEOUT_SECONDS", "30")),
        DEFAULT_CRON_JOB_LOCK_TTL_SECONDS / 2,
    )


async def flush_accounting_deliveries(
    writer: "DBSpendUpdateWriter", prisma_client: "PrismaClient", proxy_logging_obj: "ProxyLogging"
) -> None:
    if not _applies_deliveries():
        return
    repository: Final = AccountingDeliveryRepository(
        cast(  # cast-ok: PrismaClient.tx owns writer routing and yields the generated transaction
            LedgerDatabase, prisma_client
        ),
        drain_lock=DrainLock(writer.pod_lock_manager.pod_id, timedelta(seconds=DEFAULT_CRON_JOB_LOCK_TTL_SECONDS)),
        transaction_timeout=timedelta(
            seconds=float(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_TRANSACTION_TIMEOUT_SECONDS", "60"))
        ),
    )
    started: Final = time.monotonic()
    try:
        await _apply_pending_deliveries(
            writer, prisma_client, proxy_logging_obj, repository, started + _drain_seconds()
        )
    finally:
        await repository.release_drain_lock()
    await _clean_up_and_report(writer, repository, proxy_logging_obj, started)


async def _apply_pending_deliveries(
    writer: "DBSpendUpdateWriter",
    prisma_client: "PrismaClient",
    proxy_logging_obj: "ProxyLogging",
    repository: AccountingDeliveryRepository,
    deadline: float,
) -> None:
    apply_errors: Final[list[Exception]] = []  # mutable-ok: the key is rechecked once the transaction has released

    async def apply(
        transaction: LedgerTransaction,
        deliveries: tuple[DeliveryProjection, ...],
        lock_timeout_ms: int | None = None,
    ) -> AppliedDeliveries:
        try:
            return await apply_deliveries(
                transaction,
                deliveries,
                prisma_client=prisma_client,
                writer=writer,
                proxy_logging_obj=proxy_logging_obj,
                lock_timeout_ms=lock_timeout_ms,
            )
        except Exception as apply_error:
            apply_errors.append(apply_error)
            raise

    apply_without_waiting: Final = partial(apply, lock_timeout_ms=_NO_WAIT_LOCK_TIMEOUT_MS)

    batch_size: Final = int(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", "500"))

    async def run_batch(*, retry_only: bool) -> DeliveryBatchResult[AppliedDeliveries]:
        try:
            result: Final = await repository.apply_pending(
                apply,
                batch_size=batch_size,
                retry_only=retry_only,
                lock_group=_locked_teams,
                retry_batch_size=batch_size,
                apply_without_waiting=apply_without_waiting,
            )
        finally:
            failures: Final = tuple(apply_errors)
            apply_errors.clear()
            await _recheck_team_spend_key(failures, prisma_client)
        for applied in result.committed:
            await writer.invalidate_accounting_entities(applied.contributions, proxy_logging_obj)
            await CustomerBudgetAlerting.detect_committed_batch(
                entity_transactions(applied.contributions),
                prisma_client,
                proxy_logging_obj.internal_usage_cache.dual_cache,
                windows=applied.windows,
            )
        if result.deferred:
            record_deferred(result.deferred)
            verbose_proxy_logger.info(
                "Accounting delivery left %d requests for a later flush after %s", result.deferred, result.error
            )
        if result.parked:
            verbose_proxy_logger.error(
                "Accounting delivery parked %d requests after isolated failures", len(result.parked)
            )
            await _alert(
                proxy_logging_obj,
                message=f"Accounting delivery parked {len(result.parked)} requests. Included spend totals require repair.",
            )
        return result

    async def drain() -> None:
        fresh_deadline: Final = time.monotonic() + 5
        for _ in range(batch_size):
            if not _filled(await run_batch(retry_only=False), batch_size) or time.monotonic() >= fresh_deadline:
                break
        retry_deadline: Final = time.monotonic() + 5
        for _ in range(batch_size):
            if time.monotonic() >= retry_deadline or not _progressed(await run_batch(retry_only=True)):
                break

    try:
        await asyncio.wait_for(drain(), timeout=max(deadline - time.monotonic(), 0))
    except asyncio.TimeoutError:
        verbose_proxy_logger.info(
            "Accounting delivery stopped a drain that reached its time limit, and the rest stays pending"
        )


async def _clean_up_and_report(
    writer: "DBSpendUpdateWriter",
    repository: AccountingDeliveryRepository,
    proxy_logging_obj: "ProxyLogging",
    started: float,
) -> None:
    batch_size: Final = int(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", "500"))
    acquired: Final = await writer.pod_lock_manager.acquire_lock(cronjob_id=_JOB, allow_reentrant=False)
    if acquired is False:
        return
    try:
        retention_days: Final = int(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_RETENTION_DAYS", "1"))
        cleanup_deadline: Final = time.monotonic() + 5
        for _ in range(batch_size):
            if (
                await repository.cleanup_applied(retention_days=retention_days, batch_size=batch_size * 2)
                < batch_size * 2
                or time.monotonic() >= cleanup_deadline
            ):
                break
        await _report(writer, repository, proxy_logging_obj, time.monotonic() - started)
    finally:
        if acquired:
            await writer.pod_lock_manager.release_lock(cronjob_id=_JOB)


async def _report(
    writer: "DBSpendUpdateWriter",
    repository: AccountingDeliveryRepository,
    proxy_logging_obj: _AccountingAlerts,
    seconds: float,
) -> None:
    backlog: Final = await repository.backlog()
    record_backlog(backlog, seconds)
    interval: Final = float(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_CHECK_INTERVAL_SECONDS", "900"))
    if writer.accounting_storage_checks.due(interval):
        storage: Final = await repository.storage()
        record_storage(storage)
        if storage.batch_count >= int(
            os.environ.get("LITELLM_ACCOUNTING_BATCH_DELIVERY_ALERT_COUNT", "1000000")
        ) or storage.table_bytes >= int(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_ALERT_BYTES", "1073741824")):
            await _alert(
                proxy_logging_obj,
                message=f"Accounting delivery storage requires review. Retained batches={storage.batch_count}, table bytes={storage.table_bytes}.",
            )
    if backlog.oldest_pending_seconds > 300 and writer.accounting_delay_alerts.due(interval):
        await _alert(
            proxy_logging_obj,
            message=f"Accounting deliveries are delayed. Pending={backlog.pending_count}, oldest={backlog.oldest_pending_seconds:.0f}s.",
        )


async def _alert(alerts: _AccountingAlerts, message: str) -> None:
    await alerts.alerting_handler(message=message, level="High", alert_type=AlertType.failed_tracking_spend)
