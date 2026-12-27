"""The row-lock budget every spend rollup transaction runs under.

A rollup upsert that waits on a row another pod holds keeps its pooled
connection for as long as it waits. ``lock_timeout`` bounds that wait, so a
long holder costs the fleet one aborted statement per waiter instead of a
connection pinned until the chain drains. The aborted statement never applied,
so the caller requeues its rows (SQLSTATE 55P03, see
``PrismaDBExceptionHandler.is_lock_timeout_error``).

``SET LOCAL`` lasts for the enclosing transaction only and is issued as the first
statement of every rollup transaction. It is not ``set_config(..., true)``, which
pins the connection behind AWS RDS Proxy. ``SET`` takes no bind parameters, so the
integer millisecond budget is formatted into the statement.
"""

from typing_extensions import LiteralString

from litellm.constants import SPEND_ROLLUP_LOCK_TIMEOUT_MS
from litellm.proxy.db.db_transaction_queue.spend_logs_partition_manager import trusted_sql
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions as database_transactions


def lock_timeout_sql(timeout_ms: int) -> LiteralString:
    return trusted_sql(f"SET LOCAL lock_timeout = {int(timeout_ms)}")


def rollup_lock_timeout_sql(timeout_ms: int | None = None) -> LiteralString:
    return lock_timeout_sql(SPEND_ROLLUP_LOCK_TIMEOUT_MS if timeout_ms is None else timeout_ms)


async def apply_rollup_lock_timeout(
    transaction: database_transactions.QueryTransaction, timeout_ms: int | None = None
) -> None:
    """Bound the row-lock waits of the open ``transaction`` for the rest of its life."""
    _ = await database_rows.SpendLogDeliveryRowsRepository(transaction).limit_rollup_lock_wait(
        SPEND_ROLLUP_LOCK_TIMEOUT_MS if timeout_ms is None else timeout_ms
    )
