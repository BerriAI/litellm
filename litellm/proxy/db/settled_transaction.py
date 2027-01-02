"""A transaction that finds out whether it committed when its connection dies.

Spend writes add to a running total, so sending one twice counts it twice and giving one up loses it. When the
connection to the query engine or to Postgres drops after the write was sent, the error alone cannot tell the two
apart. Postgres can: it keeps the final status of every recent transaction, so the id read when the transaction
opens is enough to ask whether it committed.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import timedelta
from types import TracebackType
from typing import TYPE_CHECKING, Final, Generic, Literal, Protocol, TypeVar

from pydantic import TypeAdapter
from typing_extensions import LiteralString, ReadOnly, TypedDict

from litellm._logging import verbose_db_logger
from litellm.proxy._types import (
    DB_CONNECTION_ERROR_TYPES,
    DB_RETRY_SAFE_ERROR_TYPES,
    DBTransactionOutcomeUnknownError,
    DBTransactionRolledBackError,
)
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler, call_with_db_reconnect_retry
from litellm.proxy.db.routing_prisma_wrapper import writer_wrapper

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


TRANSACTION_ID_SQL: Final = "SELECT txid_current()::text AS transaction_id"
TRANSACTION_STATUS_SQL: Final = "SELECT txid_status($1::text::bigint) AS status"
SPEND_TRANSACTION_TIMEOUT: Final = timedelta(seconds=60)
_ENGINE_ROLLBACK_MARGIN: Final = timedelta(seconds=5)
_FIRST_POLL_SECONDS: Final = 0.25
_MAX_POLL_SECONDS: Final = 2.0


class _TransactionIdRow(TypedDict):
    transaction_id: ReadOnly[str]


class _TransactionStatusRow(TypedDict):
    status: ReadOnly[Literal["committed", "aborted", "in progress"] | None]


_ID_ROWS: Final = TypeAdapter(tuple[_TransactionIdRow])
_STATUS_ROWS: Final = TypeAdapter(tuple[_TransactionStatusRow])


class _QueryRaw(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[object]: ...


_TransactionT = TypeVar("_TransactionT", bound=_QueryRaw)


class SettledTransaction(Generic[_TransactionT]):
    """Leaves normally only when the transaction committed, even if the reply to COMMIT was lost.

    A transaction Postgres reports as rolled back raises ``DBTransactionRolledBackError``, which every caller may
    retry. One that stays unresolved for longer than the query engine keeps a transaction open raises what it
    raised before, or ``DBTransactionOutcomeUnknownError`` when COMMIT had already been sent.
    """

    def __init__(
        self,
        prisma_client: "PrismaClient",
        transaction: AbstractAsyncContextManager[_TransactionT],
        *,
        give_up_after: timedelta = SPEND_TRANSACTION_TIMEOUT + _ENGINE_ROLLBACK_MARGIN,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._prisma_client: Final = prisma_client
        self._transaction: Final = transaction
        self._give_up_after: Final = give_up_after
        self._sleep: Final = sleep
        self._transaction_id: str | None = None

    async def __aenter__(self) -> _TransactionT:
        try:
            transaction: Final = await self._transaction.__aenter__()
        except DB_CONNECTION_ERROR_TYPES as e:
            raise _nothing_written(e) from e
        try:
            async with db_span("read_spend_transaction_id", None):
                (row,) = _ID_ROWS.validate_python(await transaction.query_raw(TRANSACTION_ID_SQL))
        except BaseException as e:
            await self._roll_back(e)
            if isinstance(e, DB_CONNECTION_ERROR_TYPES):
                raise _nothing_written(e) from e
            raise
        self._transaction_id = row["transaction_id"]
        return transaction

    async def _roll_back(self, error: BaseException) -> None:
        try:
            _ = await self._transaction.__aexit__(type(error), error, error.__traceback__)
        except Exception as rollback_error:  # noqa: BLE001  # Postgres ends it anyway, and `error` decides the retry
            if rollback_error is not error:
                verbose_db_logger.debug("Could not roll back a transaction that wrote nothing: %s", rollback_error)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool | None:
        try:
            suppressed: Final = await self._transaction.__aexit__(exc_type, exc_value, traceback)
        except Exception as commit_error:
            if isinstance(commit_error, DB_RETRY_SAFE_ERROR_TYPES):
                raise
            if PrismaDBExceptionHandler.postgres_sqlstate(commit_error) is not None:
                raise
            if await self._committed(commit_error):
                return None
            raise DBTransactionOutcomeUnknownError(str(commit_error)) from commit_error
        if not isinstance(exc_value, DB_CONNECTION_ERROR_TYPES) or isinstance(exc_value, DB_RETRY_SAFE_ERROR_TYPES):
            return suppressed
        return await self._committed(exc_value) or suppressed

    async def _committed(self, error: Exception) -> bool:
        """True once Postgres reports the commit, False when it never gave a final status."""
        status: Final = await self._final_status()
        verbose_db_logger.warning(
            "Spend tracking - lost the database connection during transaction %s, Postgres reports it as %s. Error: %s",
            self._transaction_id,
            status,
            error,
        )
        if status == "aborted":
            raise DBTransactionRolledBackError(str(error)) from error
        return status == "committed"

    async def _final_status(self) -> Literal["committed", "aborted", "unknown"]:
        clock: Final = asyncio.get_running_loop().time
        deadline: Final = clock() + self._give_up_after.total_seconds()
        delay = _FIRST_POLL_SECONDS  # rebind-ok: backs off between polls
        while True:
            status = await self._read_status()
            if status != "in progress":
                return status
            if clock() + delay > deadline:
                return "unknown"
            await self._sleep(delay)
            delay = min(delay * 2, _MAX_POLL_SECONDS)

    async def _read_status(self) -> Literal["committed", "aborted", "in progress", "unknown"]:
        async def read() -> Sequence[object]:
            writer: Final = writer_wrapper(self._prisma_client.db)
            async with db_span("read_spend_transaction_status", None):
                return await writer.query_raw(TRANSACTION_STATUS_SQL, self._transaction_id)

        try:
            rows: Final = await call_with_db_reconnect_retry(
                self._prisma_client, read, reason="spend_settle_transaction_status_failure"
            )
        except Exception as e:  # noqa: BLE001  # an unreachable database answers on a later poll
            verbose_db_logger.debug("Could not read the status of transaction %s: %s", self._transaction_id, e)
            return "in progress" if PrismaDBExceptionHandler.postgres_sqlstate(e) is None else "unknown"
        (row,) = _STATUS_ROWS.validate_python(rows)
        return row["status"] or "unknown"


def _nothing_written(error: Exception) -> Exception:
    return error if isinstance(error, DB_RETRY_SAFE_ERROR_TYPES) else DBTransactionRolledBackError(str(error))
