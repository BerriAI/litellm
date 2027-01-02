"""The row-lock budget every spend rollup transaction runs under.

A rollup upsert that waits on a row another pod holds keeps its pooled
connection for as long as it waits. ``lock_timeout`` bounds that wait, so a
long holder costs the fleet one aborted statement per waiter instead of a
connection pinned until the chain drains. The aborted statement never applied,
so the caller requeues its rows (SQLSTATE 55P03, see
``PrismaDBExceptionHandler.is_lock_timeout_error``).

``SET LOCAL`` lasts for the enclosing transaction only and is issued before the first
row lock of every rollup transaction. It is not ``set_config(..., true)``, which
pins the connection behind AWS RDS Proxy. ``SET`` takes no bind parameters, so the
integer millisecond budget is formatted into the statement.
"""

from typing import Protocol

from typing_extensions import LiteralString

from litellm.constants import SPEND_ROLLUP_LOCK_TIMEOUT_MS
from litellm.proxy.db.db_transaction_queue.spend_logs_partition_manager import trusted_sql


def lock_timeout_sql(timeout_ms: int) -> LiteralString:
    return trusted_sql(f"SET LOCAL lock_timeout = {int(timeout_ms)}")


def rollup_lock_timeout_sql(timeout_ms: int | None = None) -> LiteralString:
    return lock_timeout_sql(SPEND_ROLLUP_LOCK_TIMEOUT_MS if timeout_ms is None else timeout_ms)


class _RawExecutor(Protocol):
    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


async def apply_rollup_lock_timeout(transaction: _RawExecutor, timeout_ms: int | None = None) -> None:
    """Bound the row-lock waits of the open ``transaction`` for the rest of its life."""
    _ = await transaction.execute_raw(rollup_lock_timeout_sql(timeout_ms))
