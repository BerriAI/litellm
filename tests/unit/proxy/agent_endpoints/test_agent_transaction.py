from __future__ import annotations

from datetime import timedelta
from types import TracebackType
from typing import TYPE_CHECKING, Final, cast

import pytest
from prisma.errors import TransactionError

from litellm.proxy.agent_endpoints.agent_transaction import transaction
from litellm.proxy.agent_endpoints.change_refusal import Refused

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient


class _NoFreeConnection:
    """A primary that never gets a connection for a new transaction."""

    def __init__(self) -> None:
        self.max_waits: Final[list[timedelta]] = []

    @property
    def writer_db(self) -> _NoFreeConnection:
        return self

    def tx(self, *, max_wait: timedelta, timeout: timedelta) -> _NoFreeConnection:
        self.max_waits.append(max_wait)
        return self

    async def __aenter__(self) -> PrismaTransaction:
        raise TransactionError("Unable to start a transaction in the given time.")

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        return None


@pytest.mark.asyncio
async def test_a_transaction_that_cannot_start_is_refused_after_waiting_ten_seconds() -> None:
    client: Final = _NoFreeConnection()

    async def work(tx: PrismaTransaction) -> None:
        pytest.fail("work ran without a transaction")

    answer: Final = await transaction(cast("PrismaClient", client), work)

    assert answer == Refused("store_unavailable", "The database is unavailable. Try again.")
    assert client.max_waits == [timedelta(seconds=10)]
