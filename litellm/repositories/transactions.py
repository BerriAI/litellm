from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from typing import Final, Literal

from litellm.repositories import rust_database
from litellm.repositories.rust_database import QueryTransaction
from litellm.rust_bridge._rust import RustDatabaseFailure as QueryFailure
from litellm.rust_bridge._rust import RustForeignKeyViolation as ForeignKeyViolation
from litellm.rust_bridge._rust import RustRecordNotFound as RecordNotFound
from litellm.rust_bridge._rust import RustUniqueViolation as UniqueViolation
from litellm.rust_bridge._rust import RustWriteConflict as WriteConflict

__all__ = (
    "ForeignKeyViolation",
    "QueryFailure",
    "QueryTransaction",
    "RecordNotFound",
    "UniqueViolation",
    "WriteConflict",
    "is_connected",
    "transaction",
    "write_scope",
)


def is_connected() -> bool:
    return rust_database.current() is not None


@asynccontextmanager
async def transaction(
    client: object,
    *,
    mode: Literal["write", "read_committed", "read", "snapshot"] = "write",
    max_wait_ms: int = 2000,
    timeout_ms: int = 5000,
    statement_timeout_ms: int | None = None,
    lock_timeout_ms: int | None = None,
) -> AsyncGenerator[QueryTransaction, None]:
    database: Final = rust_database.current()
    if client is None or database is None:
        raise rust_database.NoDatabaseConnected()
    if isinstance(client, QueryTransaction):
        raise TypeError("Pass the existing transaction to the repository")
    native: Final = await database.begin_transaction(
        mode, max_wait_ms, timeout_ms, statement_timeout_ms=statement_timeout_ms, lock_timeout_ms=lock_timeout_ms
    )
    try:
        yield QueryTransaction(native)
    except BaseException:
        with suppress(QueryFailure):
            await native.finish_transaction(False)
        raise
    else:
        await native.finish_transaction(True)


@asynccontextmanager
async def write_scope(client: object) -> AsyncGenerator[QueryTransaction, None]:
    if isinstance(client, QueryTransaction):
        yield client
        return
    async with transaction(client) as created:
        yield created
