from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from typing import Final

import httpx
import pytest
from prisma.errors import DataError, RawQueryError

from litellm.proxy._types import (
    DB_RETRY_SAFE_ERROR_TYPES,
    DBTransactionOutcomeUnknownError,
    DBTransactionRolledBackError,
)
from litellm.proxy.db.exception_handler import db_write_failure_is_requeue_safe
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
from litellm.proxy.db.settled_transaction import TRANSACTION_ID_SQL, TRANSACTION_STATUS_SQL, SettledTransaction

_LOST: Final = httpx.ReadError("connection reset")
_CLOSED: Final = DataError(
    data={"user_facing_error": {"error_code": "P1017", "message": "Server has closed the connection."}}
)
_DEADLOCK: Final = RawQueryError(
    data={"user_facing_error": {"error_code": "P2010", "meta": {"code": "40P01", "message": "deadlock detected"}}}
)


class _Transaction:
    def __init__(self, id_error: Exception | None) -> None:
        self._id_error: Final = id_error

    async def query_raw(self, query: str, *args: object) -> Sequence[object]:
        assert query == TRANSACTION_ID_SQL
        if self._id_error is not None:
            raise self._id_error
        return ({"transaction_id": "4294967301"},)


class _Database:
    """Opens transactions that can fail at each step and answers status reads from a script, one entry per read."""

    def __init__(
        self,
        *statuses: str | Exception | None,
        begin_error: Exception | None = None,
        id_error: Exception | None = None,
        commit_error: Exception | None = None,
        rollback_error: Exception | None = None,
    ) -> None:
        self._statuses = iter(statuses)
        self._begin_error: Final = begin_error
        self._id_error: Final = id_error
        self._commit_error: Final = commit_error
        self._rollback_error: Final = rollback_error
        self.status_reads: tuple[tuple[object, ...], ...] = ()
        self.rolled_back = False

    @asynccontextmanager
    async def tx(self) -> AsyncIterator[_Transaction]:
        if self._begin_error is not None:
            raise self._begin_error
        try:
            yield _Transaction(self._id_error)
        except BaseException:
            self.rolled_back = True
            if self._rollback_error is not None:
                raise self._rollback_error
            raise
        if self._commit_error is not None:
            raise self._commit_error

    async def query_raw(self, query: str, *args: object) -> Sequence[object]:
        assert query == TRANSACTION_STATUS_SQL
        self.status_reads = (*self.status_reads, args)
        status: Final = next(self._statuses)
        if isinstance(status, Exception):
            raise status
        return ({"status": status},)


async def _no_sleep(seconds: float) -> None:
    return None


async def _run(database: _Database, body_error: Exception | None = None, *, give_up_after: int = 60) -> None:
    async with SettledTransaction(
        SimpleNamespace(db=database), database.tx(), give_up_after=timedelta(seconds=give_up_after), sleep=_no_sleep
    ):
        if body_error is not None:
            raise body_error


@pytest.mark.parametrize("commit_error", [_LOST, _CLOSED, httpx.RemoteProtocolError("Server disconnected")])
@pytest.mark.asyncio
async def test_a_lost_commit_reply_is_a_success_when_postgres_reports_the_commit(commit_error: Exception) -> None:
    database: Final = _Database("in progress", "committed", commit_error=commit_error)

    await _run(database)

    assert database.status_reads == (("4294967301",), ("4294967301",))


@pytest.mark.parametrize(
    ("commit_error", "body_error"),
    [(_LOST, None), (_CLOSED, None), (None, _LOST), (None, httpx.ReadTimeout("no reply"))],
)
@pytest.mark.asyncio
async def test_a_reported_rollback_may_be_retried(commit_error: Exception | None, body_error: Exception | None) -> None:
    database: Final = _Database("in progress", "aborted", commit_error=commit_error)

    with pytest.raises(DBTransactionRolledBackError) as raised:
        await _run(database, body_error)

    assert isinstance(raised.value, DB_RETRY_SAFE_ERROR_TYPES)
    assert db_write_failure_is_requeue_safe(raised.value)


@pytest.mark.asyncio
async def test_the_status_is_read_again_until_the_database_is_back() -> None:
    database: Final = _Database(httpx.ConnectError("refused"), _CLOSED, "committed", commit_error=_LOST)

    await _run(database)

    assert len(database.status_reads) == 3


@pytest.mark.parametrize(
    ("database", "give_up_after"),
    [
        pytest.param(_Database(None, commit_error=_CLOSED), 60, id="status no longer kept"),
        pytest.param(_Database(_DEADLOCK, commit_error=_CLOSED), 60, id="status query refused"),
        pytest.param(_Database("in progress", commit_error=_CLOSED), 0, id="still open at the deadline"),
        pytest.param(_Database(_LOST, commit_error=_CLOSED), 0, id="database still down at the deadline"),
    ],
)
@pytest.mark.asyncio
async def test_an_unresolved_commit_is_never_sent_again(database: _Database, give_up_after: int) -> None:
    with pytest.raises(DBTransactionOutcomeUnknownError) as raised:
        await _run(database, give_up_after=give_up_after)

    assert not isinstance(raised.value, DB_RETRY_SAFE_ERROR_TYPES)
    assert not db_write_failure_is_requeue_safe(raised.value)


@pytest.mark.asyncio
async def test_an_unresolved_statement_keeps_its_own_error() -> None:
    with pytest.raises(httpx.ReadError):
        await _run(_Database(None), _LOST)


@pytest.mark.parametrize(
    ("commit_error", "body_error"),
    [
        (httpx.ConnectError("refused"), None),
        (_DEADLOCK, None),
        (None, httpx.ConnectError("refused")),
        (None, _DEADLOCK),
        (None, ValueError("not a database error")),
    ],
)
@pytest.mark.asyncio
async def test_a_failure_with_a_known_outcome_is_raised_unchanged_without_a_status_read(
    commit_error: Exception | None, body_error: Exception | None
) -> None:
    database: Final = _Database(commit_error=commit_error)

    with pytest.raises(type(commit_error or body_error)) as raised:
        await _run(database, body_error)

    assert raised.value is (commit_error or body_error)
    assert database.status_reads == ()


@pytest.mark.parametrize("step", ["begin_error", "id_error"])
@pytest.mark.parametrize(
    ("error", "expected"), [(_LOST, DBTransactionRolledBackError), (httpx.ConnectError("refused"), httpx.ConnectError)]
)
@pytest.mark.asyncio
async def test_a_connection_lost_before_the_first_write_may_be_retried(
    step: str, error: Exception, expected: type[Exception]
) -> None:
    database: Final = _Database(**{step: error})

    with pytest.raises(expected):
        await _run(database)

    assert database.rolled_back is (step == "id_error")
    assert database.status_reads == ()


@pytest.mark.parametrize("id_error", [_LOST, httpx.ConnectError("refused"), _DEADLOCK, ValueError("bad row")])
@pytest.mark.asyncio
async def test_a_failed_rollback_does_not_hide_that_nothing_was_written(id_error: Exception) -> None:
    database: Final = _Database(id_error=id_error, rollback_error=httpx.ReadError("connection reset again"))

    with pytest.raises(Exception) as raised:  # noqa: B017, PT011  # any type will do, the retry rule is what matters
        await _run(database)

    assert database.rolled_back
    assert db_write_failure_is_requeue_safe(raised.value)


@pytest.mark.asyncio
async def test_the_status_comes_from_the_writer_since_a_replica_can_lag_behind_the_commit() -> None:
    writer: Final = _Database("committed", commit_error=_LOST)
    reader: Final = _Database("aborted")
    routed: Final = RoutingPrismaWrapper(writer=writer, reader=reader)

    async with SettledTransaction(SimpleNamespace(db=routed), writer.tx(), sleep=_no_sleep):
        pass

    assert (len(writer.status_reads), len(reader.status_reads)) == (1, 0)
