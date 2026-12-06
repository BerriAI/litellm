from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from inspect import isawaitable
from typing import Final
from unittest.mock import Mock

import pytest

from litellm.repositories import budget_limits_repository


class _MockedDbTransaction:
    """A transaction over a mocked client's `db`: table actions and raw queries reach the mocks the test set up."""

    def __init__(self, db: object) -> None:
        self._db = db

    def __getattr__(self, name: str) -> object:
        return getattr(self._db, name)

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        rows: Final = getattr(self._db, "query_raw")(query, *args)
        resolved: Final = await rows if isawaitable(rows) else None
        return resolved if isinstance(resolved, list) else []


class _MockedTransactions:
    def __init__(self, client: object) -> None:
        self._client = client

    @asynccontextmanager
    async def reset_record_tx(self) -> AsyncIterator[_MockedDbTransaction]:
        yield _MockedDbTransaction(getattr(self._client, "db"))


@pytest.fixture(autouse=True)
def _mocked_prisma_clients_open_transactions_on_their_db(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Endpoint tests here mock Prisma with `Mock` objects that cannot open a transaction. Only those clients are
    adapted, to a transaction over their own `db`, and the real reset-record helper still locks, merges, and writes."""
    real: Final = budget_limits_repository.write_preserving_reset_record

    async def on_mocked_db(
        prisma_client: budget_limits_repository.TransactionSource,
        table: budget_limits_repository.ResetRecordTable,
        row_id: str,
        data: Mapping[str, object],
        write: Callable[[budget_limits_repository.ResetRecordTransaction, Mapping[str, object]], Awaitable[object]],
    ) -> object:
        source: Final[budget_limits_repository.TransactionSource] = (
            _MockedTransactions(prisma_client) if isinstance(prisma_client, Mock) else prisma_client
        )
        return await real(source, table, row_id, data, write)

    monkeypatch.setattr(budget_limits_repository, "write_preserving_reset_record", on_mocked_db)
    yield
