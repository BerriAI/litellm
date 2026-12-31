import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta
from typing import Final, Literal, Protocol

from litellm._logging import verbose_proxy_logger


class RepeatableReadTransaction(Protocol):
    async def query_raw(self, query: str, /, *args: object) -> Sequence[Mapping[str, object]] | None: ...

    async def execute_raw(self, query: str, /, *args: object) -> int: ...


class _Engine(Protocol):
    async def start_transaction(self, *, content: str) -> str: ...

    async def commit_transaction(self, tx_id: str) -> None: ...

    async def rollback_transaction(self, tx_id: str) -> None: ...


class _EngineTransaction(RepeatableReadTransaction, Protocol):
    _tx_id: str | None

    @property
    def _engine(self) -> _Engine: ...


class RepeatableReadConnection(Protocol):
    def _copy(self) -> _EngineTransaction: ...


def repeatable_read_transaction(
    database: RepeatableReadConnection, *, max_wait: timedelta, timeout: timedelta
) -> AbstractAsyncContextManager[RepeatableReadTransaction]:
    return transaction_with_isolation(database, max_wait=max_wait, timeout=timeout, isolation_level="RepeatableRead")


@asynccontextmanager
async def transaction_with_isolation(
    database: RepeatableReadConnection,
    *,
    max_wait: timedelta,
    timeout: timedelta,
    isolation_level: Literal["ReadCommitted", "RepeatableRead"],
) -> AsyncGenerator[RepeatableReadTransaction]:
    """Prisma's `tx()` cannot set an isolation level, and in pgbouncer mode no later statement can either."""
    transaction: Final = database._copy()  # pyright: ignore[reportPrivateUsage]  # Prisma's tx() takes no isolation level
    engine: Final = transaction._engine  # pyright: ignore[reportPrivateUsage]  # Prisma's tx() takes no isolation level
    transaction_id: Final = await engine.start_transaction(
        content=json.dumps(
            {
                "timeout": int(timeout.total_seconds() * 1000),
                "max_wait": int(max_wait.total_seconds() * 1000),
                "isolation_level": isolation_level,
            }
        )
    )
    transaction._tx_id = transaction_id  # pyright: ignore[reportPrivateUsage]  # Prisma's tx() takes no isolation level
    try:
        yield transaction
    except BaseException:
        try:
            await engine.rollback_transaction(transaction_id)
        except Exception as rollback_error:  # noqa: BLE001  # the caller's own failure is the one to raise
            verbose_proxy_logger.warning("Transaction rollback failed: %s", rollback_error)
        raise
    await engine.commit_transaction(transaction_id)
