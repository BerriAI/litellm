import logging
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm._logging import verbose_proxy_logger
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.proxy.db.pgbouncer import PGBOUNCER_POOLED_ENV_VAR
from litellm.repositories.database import Database, refuse_unreachable_native_pool
from litellm.rust_bridge._rust import RustDatabaseFailure

WRITER_URL: Final = "postgresql://litellm:secret@db.invalid:5432/proxy?connection_limit=3"
READER_URL: Final = "postgresql://reader:secret@replica.invalid:5432/proxy?connection_limit=3"
NATIVE_CONNECTIONS: Final = 2
UNREACHABLE_URL: Final = "postgresql://litellm@127.0.0.1:1/proxy?pool_timeout=1"
POOL_TIMED_OUT: Final = "database query failed: pool timed out while waiting for an open connection"


def _prisma(aclose: AsyncMock | None = None) -> MagicMock:
    return MagicMock(aclose=aclose or AsyncMock())


@pytest.fixture
def static_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IAM_TOKEN_DB_AUTH", raising=False)
    monkeypatch.delenv("AZURE_POSTGRESQL_AUTH", raising=False)
    monkeypatch.delenv(PGBOUNCER_POOLED_ENV_VAR, raising=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("static_password")
async def test_closing_the_database_closes_prisma() -> None:
    aclose: Final = AsyncMock()
    database: Final = await Database.open(
        _prisma(aclose), WRITER_URL, None, writer_connections=NATIVE_CONNECTIONS, reader_connections=NATIVE_CONNECTIONS
    )

    aclose.assert_not_awaited()
    await database.aclose()

    aclose.assert_awaited_once()


def _task_names(database: Database) -> tuple[str, ...]:
    return tuple(task.get_coro().__qualname__ for task in database.tasks)


@pytest.mark.asyncio
@pytest.mark.usefixtures("static_password")
async def test_static_password_runs_no_background_task() -> None:
    database: Final = await Database.open(
        _prisma(), WRITER_URL, READER_URL, writer_connections=NATIVE_CONNECTIONS, reader_connections=NATIVE_CONNECTIONS
    )

    assert _task_names(database) == ()
    await database.aclose()


@pytest.mark.asyncio
async def test_closing_the_database_stops_both_token_refreshes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "true")
    monkeypatch.delenv("AZURE_POSTGRESQL_AUTH", raising=False)
    monkeypatch.delenv(PGBOUNCER_POOLED_ENV_VAR, raising=False)
    database: Final = await Database.open(
        _prisma(), WRITER_URL, READER_URL, writer_connections=NATIVE_CONNECTIONS, reader_connections=NATIVE_CONNECTIONS
    )
    assert _task_names(database) == ("keep_token_fresh", "keep_token_fresh")

    await database.aclose()

    assert all(task.done() for task in database.tasks)
    assert database.tasks[0].cancelled() and database.tasks[1].cancelled()


@pytest.mark.asyncio
async def test_a_reader_with_no_native_share_gets_no_pool_and_no_token_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "true")
    monkeypatch.delenv("AZURE_POSTGRESQL_AUTH", raising=False)
    monkeypatch.delenv(PGBOUNCER_POOLED_ENV_VAR, raising=False)
    database: Final = await Database.open(
        _prisma(), WRITER_URL, READER_URL, writer_connections=NATIVE_CONNECTIONS, reader_connections=0
    )

    assert _task_names(database) == ("keep_token_fresh",)
    await database.aclose()


@pytest.mark.asyncio
async def test_rejected_native_settings_still_close_prisma() -> None:
    aclose: Final = AsyncMock()

    with pytest.raises(ValueError, match="must name a host and a user"):
        await Database.open(
            _prisma(aclose),
            "postgresql://db.invalid/proxy",
            None,
            writer_connections=NATIVE_CONNECTIONS,
            reader_connections=NATIVE_CONNECTIONS,
        )

    aclose.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("static_password")
async def test_rejected_reader_settings_still_close_prisma() -> None:
    aclose: Final = AsyncMock()

    with pytest.raises(ValueError, match="must name a host and a user"):
        await Database.open(
            _prisma(aclose),
            WRITER_URL,
            "postgresql://replica.invalid/proxy",
            writer_connections=NATIVE_CONNECTIONS,
            reader_connections=NATIVE_CONNECTIONS,
        )

    aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_zero_native_connections_open_no_native_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "true")
    aclose: Final = AsyncMock()

    database: Final = await Database.open(
        _prisma(aclose),
        "postgresql://db.invalid/proxy",
        "postgresql://replica.invalid/proxy",
        writer_connections=0,
        reader_connections=0,
    )

    assert (database.native, database.tasks) == (None, ())
    await database.aclose()
    aclose.assert_awaited_once()


def _raise(error: Exception) -> None:
    raise error


@pytest.mark.asyncio
@pytest.mark.usefixtures("static_password")
async def test_boot_refuses_an_unreachable_native_pool(caplog: pytest.LogCaptureFixture) -> None:
    database: Final = await Database.open(
        _prisma(), UNREACHABLE_URL, None, writer_connections=NATIVE_CONNECTIONS, reader_connections=NATIVE_CONNECTIONS
    )

    with (
        caplog.at_level(logging.ERROR, logger=verbose_proxy_logger.name),
        pytest.raises(RustDatabaseFailure) as refused,
    ):
        await refuse_unreachable_native_pool(database, raise_unless_tolerated=_raise)
    await database.aclose()

    assert (str(refused.value), refused.value.unavailable) == (POOL_TIMED_OUT, True)
    assert [record.getMessage() for record in caplog.records if "Native database pool" in record.getMessage()] == [
        "Native database pool cannot reach the database, so key reads and other operations ported to it would fail"
        f" on first use. Cause: {POOL_TIMED_OUT}"
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("static_password")
async def test_boot_continues_when_the_caller_tolerates_an_unreachable_native_pool() -> None:
    database: Final = await Database.open(
        _prisma(), UNREACHABLE_URL, None, writer_connections=NATIVE_CONNECTIONS, reader_connections=NATIVE_CONNECTIONS
    )
    raise_unless_tolerated: Final = MagicMock()

    await refuse_unreachable_native_pool(database, raise_unless_tolerated=raise_unless_tolerated)
    await database.aclose()

    ((failure,), _) = raise_unless_tolerated.call_args
    assert (type(failure), str(failure)) == (RustDatabaseFailure, POOL_TIMED_OUT)


@pytest.mark.asyncio
@pytest.mark.usefixtures("static_password")
async def test_boot_gives_up_on_a_native_pool_ping_that_outlasts_its_deadline() -> None:
    database: Final = await Database.open(
        _prisma(),
        "postgresql://litellm@127.0.0.1:1/proxy?pool_timeout=30",
        None,
        writer_connections=NATIVE_CONNECTIONS,
        reader_connections=NATIVE_CONNECTIONS,
    )

    with pytest.raises(DBLookupDeadlineExceeded) as refused:
        await refuse_unreachable_native_pool(database, raise_unless_tolerated=_raise, deadline_seconds=0.2)
    await database.aclose()

    assert str(refused.value) == "native pool ping lookup did not answer within 0.2s"


@pytest.mark.asyncio
async def test_boot_has_nothing_to_refuse_without_a_native_pool() -> None:
    prisma_only: Final = await Database.open(_prisma(), WRITER_URL, None, writer_connections=0, reader_connections=0)
    raise_unless_tolerated: Final = MagicMock()

    await refuse_unreachable_native_pool(prisma_only, raise_unless_tolerated=raise_unless_tolerated)
    await refuse_unreachable_native_pool(None, raise_unless_tolerated=raise_unless_tolerated)
    await prisma_only.aclose()

    raise_unless_tolerated.assert_not_called()
