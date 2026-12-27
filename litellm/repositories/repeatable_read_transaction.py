import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Final, Literal, Protocol, TypeVar

from litellm._logging import verbose_proxy_logger


class RepeatableReadTransaction(Protocol):
    async def query_raw(self, query: str, /, *args: object) -> Sequence[Mapping[str, object]] | None: ...

    async def execute_raw(self, query: str, /, *args: object) -> int: ...


class _Engine(Protocol):
    async def start_transaction(self, *, content: str) -> str: ...

    async def commit_transaction(self, tx_id: str) -> None: ...

    async def rollback_transaction(self, tx_id: str) -> None: ...


class EngineTransaction(Protocol):
    _tx_id: str | None

    @property
    def _engine(self) -> _Engine: ...


class _EngineTransaction(RepeatableReadTransaction, EngineTransaction, Protocol): ...


class RepeatableReadConnection(Protocol):
    def _copy(self) -> _EngineTransaction: ...


TransactionT_co = TypeVar("TransactionT_co", bound=EngineTransaction, covariant=True)


class EngineConnection(Protocol[TransactionT_co]):
    def _copy(self) -> TransactionT_co: ...


@asynccontextmanager
async def repeatable_read_transaction(
    database: RepeatableReadConnection, *, max_wait: timedelta, timeout: timedelta
) -> AsyncGenerator[RepeatableReadTransaction]:
    async with _transaction(database, "RepeatableRead", max_wait=max_wait, timeout=timeout) as transaction:
        yield transaction


@asynccontextmanager
async def read_committed_transaction(
    database: EngineConnection[TransactionT_co], *, max_wait: timedelta, timeout: timedelta
) -> AsyncGenerator[TransactionT_co]:
    async with _transaction(database, "ReadCommitted", max_wait=max_wait, timeout=timeout) as transaction:
        yield transaction


@asynccontextmanager
async def _transaction(
    database: EngineConnection[TransactionT_co],
    isolation_level: Literal["ReadCommitted", "RepeatableRead"],
    *,
    max_wait: timedelta,
    timeout: timedelta,
) -> AsyncGenerator[TransactionT_co]:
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
            verbose_proxy_logger.warning("%s transaction rollback failed: %s", isolation_level, rollback_error)
        raise
    await engine.commit_transaction(transaction_id)
