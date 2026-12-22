from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from datetime import timedelta
from types import SimpleNamespace, TracebackType
from typing import TYPE_CHECKING, Final, cast

import pytest
from prisma.errors import TransactionError

from litellm.proxy.agent_endpoints import agent_transaction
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


@pytest.mark.asyncio
async def test_a_fifth_save_waits_for_one_of_four_to_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    fresh: Final = asyncio.Semaphore(
        agent_transaction._SLOTS._value
    )  # a semaphore binds to the loop it first blocks on
    monkeypatch.setattr(agent_transaction, "_SLOTS", fresh)
    opened: Final[list[int]] = []
    release: Final = asyncio.Event()

    async def execute_raw(query: str) -> int:
        return 0

    @contextlib.asynccontextmanager
    async def tx(*, max_wait: timedelta, timeout: timedelta) -> AsyncGenerator[PrismaTransaction]:
        yield cast("PrismaTransaction", SimpleNamespace(execute_raw=execute_raw))

    client: Final = cast("PrismaClient", SimpleNamespace(writer_db=SimpleNamespace(tx=tx)))

    async def work(_: PrismaTransaction) -> int:
        opened.append(len(opened))
        await release.wait()
        return 1

    saves: Final = [asyncio.create_task(transaction(client, work)) for _ in range(6)]
    for _ in range(50):
        await asyncio.sleep(0)
    assert len(opened) == 4
    release.set()
    assert await asyncio.gather(*saves) == [1] * 6
