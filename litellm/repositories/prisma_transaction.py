import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Final, Literal, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.repositories.prisma_protocols import EngineConnection, TransactionT_co

IsolationLevel: TypeAlias = Literal["ReadCommitted", "RepeatableRead"]


@asynccontextmanager
async def isolated_transaction(
    database: EngineConnection[TransactionT_co],
    *,
    isolation_level: IsolationLevel,
    max_wait: timedelta = timedelta(seconds=2),
    timeout: timedelta = timedelta(seconds=5),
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
            verbose_proxy_logger.warning("Prisma transaction rollback failed: %s", rollback_error)
        raise
    await engine.commit_transaction(transaction_id)
