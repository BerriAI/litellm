"""An ``AsyncMock`` standing in for a ``prisma_client.db`` method that reached the engine,
marking the DB I/O witness the way ``_TrackedPrismaEngine`` does, so the producer under test
emits its service event."""

from collections.abc import Mapping, Sequence
from typing import Final, TypeVar
from unittest.mock import AsyncMock, MagicMock

from prisma.errors import DataError

from litellm.proxy.db.log_db_metrics import record_db_io
from litellm.proxy.db.settled_transaction import TRANSACTION_ID_SQL, TRANSACTION_STATUS_SQL

_T = TypeVar("_T")


def engine_call(return_value: _T | None = None) -> AsyncMock:
    async def run(*args: object, **kwargs: object) -> _T | None:
        record_db_io()
        return return_value

    return AsyncMock(side_effect=run)


def transaction_rows(query: str, status: str | None = None) -> tuple[Mapping[str, str | None], ...] | None:
    """What Postgres answers when a transaction asks for its id or its final status, None for any other query."""
    if query == TRANSACTION_ID_SQL:
        return ({"transaction_id": "771"},)
    if query == TRANSACTION_STATUS_SQL:
        return ({"status": status},)
    return None


def transaction_query_raw(rows: Sequence[object] = ()) -> AsyncMock:
    async def run(query: str, *args: object) -> Sequence[object]:
        record_db_io()
        return transaction_rows(query) or rows

    return AsyncMock(side_effect=run)


def open_transactions_on(db: MagicMock) -> None:
    """Make ``db.tx()`` hand out ``db`` itself, so statements sent inside a transaction reach the same mocks."""
    db.query_raw = transaction_query_raw()
    db.tx.return_value.__aenter__ = AsyncMock(return_value=db)
    db.tx.return_value.__aexit__ = AsyncMock(return_value=None)


class RecordingReadTransaction:
    """The transaction ``query_raw_within_statement_timeout`` opens on ``read_db``, keeping its ``SET LOCAL`` statements."""

    def __init__(self, query_raw: AsyncMock) -> None:
        self.statements: tuple[str, ...] = ()
        self.query_raw: AsyncMock = query_raw

    async def execute_raw(self, sql: str) -> int:
        self.statements = (*self.statements, sql)
        return 0

    async def __aenter__(self) -> "RecordingReadTransaction":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        pass


def statement_timeout_reads(prisma: MagicMock, query_raw: AsyncMock) -> RecordingReadTransaction:
    """Make ``prisma.read_db.tx()`` hand out one recording transaction whose raw reads answer with ``query_raw``."""
    transaction: Final = RecordingReadTransaction(query_raw)
    prisma.read_db.tx = MagicMock(return_value=transaction)
    return transaction


def statement_timeout_error() -> DataError:
    """The error prisma raises when Postgres cancels a statement under ``statement_timeout`` (SQLSTATE 57014)."""
    message: Final = "canceling statement due to statement timeout"
    return DataError(
        data={
            "user_facing_error": {
                "is_panic": False,
                "message": f"Error querying the database: {message}",
                "meta": {"code": "57014", "message": message},
            }
        }
    )


class _DelegatingReadTransaction:
    """``read_db.tx()`` of a hand-written prisma fake: raw reads go to the fake's ``db.query_raw``."""

    def __init__(self, db: object) -> None:
        self.db: Final = db
        self.statements: tuple[str, ...] = ()

    async def execute_raw(self, sql: str) -> int:
        self.statements = (*self.statements, sql)
        return 0

    async def query_raw(self, sql: str, *args: object) -> object:
        return await getattr(self.db, "query_raw")(sql, *args)

    async def __aenter__(self) -> "_DelegatingReadTransaction":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        pass


class ReadTargetOf:
    """What a prisma fake returns from ``read_db``: ``tx()`` opens a transaction over the fake's ``db``."""

    def __init__(self, db: object) -> None:
        self.db: Final = db

    def tx(self, **kwargs: object) -> _DelegatingReadTransaction:
        return _DelegatingReadTransaction(self.db)
