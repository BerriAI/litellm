import os
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    Protocol,
    cast,  # noqa: TID251  # generated Prisma transaction signatures cannot express the borrowed transaction protocol
)

from redis.exceptions import RedisError

from litellm._logging import verbose_proxy_logger
from litellm.accounting.application import AppliedDeliveries, apply_deliveries
from litellm.accounting.delivery_projection import entity_transactions, project_deliveries
from litellm.accounting.metrics import record_backlog, record_deferred, record_storage
from litellm.caching.redis_cache import RedisCache, RedisCircuitBreakerOpenError
from litellm.proxy.db.db_spend_update_writer import charged_team_ids
from litellm.proxy.spend_tracking.customer_budget_alerts import CustomerBudgetAlerting
from litellm.repositories.accounting_delivery_repository import (
    AccountingDeliveryRepository,
    DeliveryBatchResult,
    DeliveryProjection,
    LedgerDatabase,
    LedgerTransaction,
)
from litellm.types.integrations.slack_alerting import AlertType

if TYPE_CHECKING:
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
    from litellm.proxy.utils import PrismaClient, ProxyLogging


class _AccountingAlerts(Protocol):
    async def alerting_handler(
        self, message: str, level: Literal["Low", "Medium", "High"], alert_type: AlertType
    ) -> None: ...


class _RunBatch(Protocol):
    async def __call__(self, *, retry_only: bool) -> DeliveryBatchResult[AppliedDeliveries]: ...


_JOB: Final = "accounting_delivery"


def _filled(result: DeliveryBatchResult[object], batch_size: int) -> bool:
    return result.applied + len(result.parked) >= batch_size


def _progressed(result: DeliveryBatchResult[object]) -> bool:
    return bool(result.applied or result.failed)


def _locked_teams(delivery: DeliveryProjection) -> tuple[str, ...]:
    return charged_team_ids(entity_transactions(project_deliveries((delivery,))))


def _slot(index: int) -> str:
    return f"{_JOB}_slot_{index}"


async def _first_free_slot(locks: "PodLockManager", limit: int) -> str | None:
    for slot in map(_slot, range(limit)):
        if await locks.acquire_lock(cronjob_id=slot):
            return slot
    return None


async def _redis_answers(locks: "PodLockManager", cache: RedisCache) -> bool:
    try:
        await cache.async_get_cache(locks.get_redis_lock_key(_slot(0)), raise_on_error=True)
    except (RedisError, RedisCircuitBreakerOpenError):
        return False
    return True


@asynccontextmanager
async def _delivery_slot(locks: "PodLockManager") -> AsyncGenerator[bool]:
    limit: Final = int(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_MAX_WORKERS", "0"))
    cache: Final = locks.redis_cache
    if limit <= 0 or cache is None:
        yield True
        return
    slot: Final = await _first_free_slot(locks, limit)
    try:
        yield slot is not None or not await _redis_answers(locks, cache)
    finally:
        if slot is not None:
            await locks.release_lock(cronjob_id=slot)


async def _deliver(run_batch: _RunBatch, batch_size: int) -> None:
    fresh_deadline: Final = time.monotonic() + 5
    for _ in range(batch_size):
        if not _filled(await run_batch(retry_only=False), batch_size) or time.monotonic() >= fresh_deadline:
            break
    retry_deadline: Final = time.monotonic() + 5
    for _ in range(batch_size):
        if time.monotonic() >= retry_deadline or not _progressed(await run_batch(retry_only=True)):
            break


async def flush_accounting_deliveries(
    writer: "DBSpendUpdateWriter", prisma_client: "PrismaClient", proxy_logging_obj: "ProxyLogging"
) -> None:
    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> AppliedDeliveries:
        return await apply_deliveries(
            transaction, deliveries, prisma_client=prisma_client, writer=writer, proxy_logging_obj=proxy_logging_obj
        )

    database: Final = cast(  # cast-ok: PrismaClient.tx owns writer routing and yields the generated transaction
        LedgerDatabase, prisma_client
    )
    repository: Final = AccountingDeliveryRepository(database)
    started: Final = time.monotonic()
    batch_size: Final = int(os.environ.get("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", "500"))

    async def run_batch(*, retry_only: bool) -> DeliveryBatchResult[AppliedDeliveries]:
        result: Final = await repository.apply_pending(
            apply, batch_size=batch_size, retry_only=retry_only, lock_group=_locked_teams, retry_batch_size=batch_size
        )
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

    async with _delivery_slot(writer.pod_lock_manager) as may_deliver:
        if may_deliver:
            await _deliver(run_batch, batch_size)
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
