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

pytestmark = pytest.mark.usefixtures("row_stores")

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


class _SlowPrimary:
    """A primary that records how each transaction ended, and commits once ``may_commit`` is set."""

    def __init__(self) -> None:
        self.ended: Final[list[str]] = []
        self.may_commit: Final = asyncio.Event()
        self.writer_db: Final = SimpleNamespace(tx=self.tx)

    @contextlib.asynccontextmanager
    async def tx(self, *, max_wait: timedelta, timeout: timedelta) -> AsyncGenerator[PrismaTransaction]:
        async def execute_raw(query: str) -> int:
            return 0

        try:
            yield cast("PrismaTransaction", SimpleNamespace(execute_raw=execute_raw))
        except BaseException:
            await asyncio.sleep(0)
            self.ended.append("rolled back")
            raise
        await self.may_commit.wait()
        self.ended.append("committed")


@pytest.fixture
def no_time_left(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deadline passes as soon as everything that can run without waiting has run."""
    monkeypatch.setattr(agent_transaction, "_DEADLINE_SECONDS", 0)
    monkeypatch.setattr(agent_transaction, "_SLOTS", asyncio.Semaphore(1))


@pytest.mark.asyncio
async def test_a_commit_that_outlasts_the_deadline_is_reported_as_saved(no_time_left: None) -> None:
    primary: Final = _SlowPrimary()

    async def work(_: PrismaTransaction) -> str:
        return "saved"

    save: Final = asyncio.create_task(transaction(cast("PrismaClient", primary), work))
    for _ in range(50):
        await asyncio.sleep(0)
    assert not save.done()
    primary.may_commit.set()
    assert await save == "saved"
    assert primary.ended == ["committed"]


@pytest.mark.asyncio
async def test_work_that_outlasts_the_deadline_is_refused_once_it_is_rolled_back(no_time_left: None) -> None:
    primary: Final = _SlowPrimary()
    client: Final = cast("PrismaClient", primary)

    async def work(_: PrismaTransaction) -> None:
        await asyncio.Event().wait()

    async def quick(_: PrismaTransaction) -> str:
        return "saved"

    refused: Final = Refused("store_unavailable", "The database is unavailable. Try again.")
    assert await asyncio.gather(transaction(client, work), transaction(client, work)) == [refused, refused]
    assert primary.ended == ["rolled back"]
    primary.may_commit.set()
    assert await transaction(client, quick) == "saved"


@pytest.mark.asyncio
async def test_a_cancelled_caller_rolls_back_and_frees_its_slot() -> None:
    primary: Final = _SlowPrimary()
    started: Final = asyncio.Event()

    async def work(_: PrismaTransaction) -> None:
        started.set()
        await asyncio.Event().wait()

    caller: Final = asyncio.create_task(transaction(cast("PrismaClient", primary), work))
    await started.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    for _ in range(5):
        await asyncio.sleep(0)
    assert primary.ended == ["rolled back"]
