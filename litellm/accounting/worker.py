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
from litellm.constants import SPEND_ROLLUP_LOCK_TIMEOUT_MS
from litellm.proxy.db.db_spend_update_writer import charged_team_ids
from litellm.proxy.db.destructive_migrations import destructive_migration_runner, is_conflict_key_mismatch
from litellm.proxy.spend_tracking.customer_budget_alerts import CustomerBudgetAlerting
from litellm.repositories.accounting_delivery_repository import (
    AccountingDeliveryRepository,
    DeliveryBatchResult,
    DeliveryProjection,
    DrainLeader,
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


def _longest_drain_interval() -> timedelta:
    from litellm.proxy import proxy_server

    return timedelta(seconds=proxy_server.proxy_batch_write_at + proxy_server.BATCH_WRITE_JITTER_MAX_SECONDS)


class _RunBatch(Protocol):
    async def __call__(self, *, retry_only: bool) -> DeliveryBatchResult[AppliedDeliveries]: ...


async def _emptied_queue(run_batch: _RunBatch, batch_size: int) -> bool:
    deadline: Final = time.monotonic() + 5
    for _ in range(batch_size):
        if not _filled(await run_batch(retry_only=False), batch_size):
            return True
        if time.monotonic() >= deadline:
            break
    return False


async def _stepped_down(
    writer: "DBSpendUpdateWriter", repository: AccountingDeliveryRepository, *, kept_up: bool
) -> bool:
    if kept_up:
        writer.accounting_drain_pace.kept_up()
        return False
    if not writer.accounting_drain_pace.fell_behind((await repository.backlog()).pending_count):
        return False
    await repository.step_down()
    verbose_proxy_logger.warning(
        "Accounting delivery gave up the drain lease after falling behind, so another pod can take it"
    )
    return True


async def flush_accounting_deliveries(
    writer: "DBSpendUpdateWriter", prisma_client: "PrismaClient", proxy_logging_obj: "ProxyLogging"
) -> None:
    if _applies_deliveries():
        await _apply_pending_deliveries(writer, prisma_client, proxy_logging_obj)


async def _apply_pending_deliveries(
    writer: "DBSpendUpdateWriter", prisma_client: "PrismaClient", proxy_logging_obj: "ProxyLogging"
) -> None:
    if writer.accounting_drain_pace.sits_out():
        return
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

    database: Final = cast(  # cast-ok: PrismaClient.tx owns writer routing and yields the generated transaction
        LedgerDatabase, prisma_client
    )
    repository: Final = AccountingDeliveryRepository(
        database,
        leader=DrainLeader(writer.pod_lock_manager.pod_id, _longest_drain_interval()),
        transaction_timeout=timedelta(
            seconds=float(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_TRANSACTION_TIMEOUT_SECONDS", "60"))
        ),
    )
    started: Final = time.monotonic()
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

    if await _stepped_down(writer, repository, kept_up=await _emptied_queue(run_batch, batch_size)):
        return
    retry_deadline: Final = time.monotonic() + 5
    for _ in range(batch_size):
        if time.monotonic() >= retry_deadline or not _progressed(await run_batch(retry_only=True)):
            break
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
