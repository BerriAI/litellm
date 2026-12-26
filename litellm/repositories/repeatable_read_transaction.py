from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta
from typing import Protocol

from litellm.proxy.db.db_span import db_span


class RepeatableReadTransaction(Protocol):
    async def query_raw(self, query: str, /, *args: object) -> Sequence[Mapping[str, object]] | None: ...

    async def execute_raw(self, query: str, /, *args: object) -> int: ...


class RepeatableReadConnection(Protocol):
    def tx(
        self, *, max_wait: timedelta, timeout: timedelta
    ) -> AbstractAsyncContextManager[RepeatableReadTransaction]: ...


@asynccontextmanager
async def repeatable_read_transaction(
    database: RepeatableReadConnection, *, max_wait: timedelta, timeout: timedelta
) -> AsyncGenerator[RepeatableReadTransaction]:
    """In pgbouncer mode Prisma runs a statement right after BEGIN, so the level is set on a chained transaction."""
    async with database.tx(max_wait=max_wait, timeout=timeout) as transaction:
        async with db_span("repeatable_read_transaction", None):
            await transaction.execute_raw("ROLLBACK AND CHAIN")
            await transaction.execute_raw("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        yield transaction
