from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

_PRUNE_AFTER_DAYS: Final = 7

LEDGER_INSERT_SQL: Final = (
    'INSERT INTO "LiteLLM_RollupBatchLedger" ("id", "backend_pid", "created_at") '
    "VALUES ($1, pg_backend_pid(), NOW())"
)


class RollupBatchNotCommitted(Exception):
    """Raised when the ledger confirms a rollup batch did not commit, so it is safe to
    requeue. The caller treats this like a never-sent error."""


class RollupBatchUnconfirmed(Exception):
    """Raised when the batch's COMMIT outcome could not be settled: the ledger read failed
    so the row's presence is unknown. The batch is logged and never requeued, because
    requeueing a batch that may have committed would double-count."""


async def ledger_row_exists(prisma_client: PrismaClient, batch_id: str) -> bool:
    row: Final = await prisma_client.db.litellm_rollupbatchledger.find_unique(where={"id": batch_id})
    return row is not None


async def settle_ambiguous_rollup(
    prisma_client: PrismaClient,
    batch_id: str,
    label: str,
    count: int,
    cause: Exception,
) -> None:
    """Settle whether a rollup batch whose COMMIT outcome is unknown was actually applied.

    Reads the ledger row that the batch transaction inserted alongside its rollup upserts.
    Present means the transaction committed (the row is visible only after COMMIT) and the
    batch is not requeued. Absent means the transaction rolled back and the batch is safe
    to requeue. A failed read means the outcome is unknown, so the batch is logged and
    never requeued (RollupBatchUnconfirmed), because requeueing a batch that may have
    committed would double-count.

    Returns normally when the batch committed. Raises RollupBatchNotCommitted when the
    batch did not commit. Raises RollupBatchUnconfirmed when the outcome could not be
    settled."""
    try:
        committed: Final = await ledger_row_exists(prisma_client, batch_id)
    except Exception as check_err:  # noqa: BLE001  # any ledger-read failure is unconfirmed
        verbose_proxy_logger.error(
            "Spend tracking - %s batch %s: ledger read failed, outcome unconfirmed, "
            "%s transactions dropped (not requeued to avoid double-counting): %s (original: %s)",
            label,
            batch_id,
            count,
            check_err,
            cause,
        )
        raise RollupBatchUnconfirmed(
            f"{label} batch {batch_id}: ledger read failed, unconfirmed"
        ) from cause
    if committed:
        verbose_proxy_logger.info(
            "Spend tracking - %s batch %s confirmed committed by ledger row, "
            "%s transactions counted",
            label,
            batch_id,
            count,
        )
        return
    raise RollupBatchNotCommitted(
        f"{label} batch {batch_id}: ledger row absent after ambiguous COMMIT"
    ) from cause


async def prune_ledger(prisma_client: PrismaClient) -> int:
    cutoff: Final = datetime.now(timezone.utc) - timedelta(days=_PRUNE_AFTER_DAYS)
    result: Final = await prisma_client.db.litellm_rollupbatchledger.delete_many(
        where={"created_at": {"lt": cutoff}},
    )
    return result
