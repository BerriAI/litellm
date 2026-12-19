import asyncio
import logging
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from litellm._logging import verbose_proxy_logger
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.proxy.db.pgbouncer import PGBOUNCER_POOLED_ENV_VAR
from litellm.repositories.database import Database, refuse_unreachable
from litellm.rust_bridge._rust import RustDatabaseFailure

WRITER_URL: Final = "postgresql://litellm:secret@db.invalid:5432/proxy?connection_limit=3"
READER_URL: Final = "postgresql://reader:secret@replica.invalid:5432/proxy?connection_limit=3"
RUST_CONNECTIONS: Final = 2


def _prisma(aclose: AsyncMock | None = None, health_check: AsyncMock | None = None) -> MagicMock:
    return MagicMock(
        aclose=aclose or AsyncMock(),
        health_check=health_check or AsyncMock(),
        attempt_db_reconnect=AsyncMock(return_value=False),
    )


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
        _prisma(aclose), WRITER_URL, None, writer_connections=RUST_CONNECTIONS, reader_connections=RUST_CONNECTIONS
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
        _prisma(), WRITER_URL, READER_URL, writer_connections=RUST_CONNECTIONS, reader_connections=RUST_CONNECTIONS
    )

    assert _task_names(database) == ()
    await database.aclose()


@pytest.mark.asyncio
async def test_closing_the_database_stops_both_token_refreshes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "true")
    monkeypatch.delenv("AZURE_POSTGRESQL_AUTH", raising=False)
    monkeypatch.delenv(PGBOUNCER_POOLED_ENV_VAR, raising=False)
    database: Final = await Database.open(
        _prisma(), WRITER_URL, READER_URL, writer_connections=RUST_CONNECTIONS, reader_connections=RUST_CONNECTIONS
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
        _prisma(), WRITER_URL, READER_URL, writer_connections=RUST_CONNECTIONS, reader_connections=0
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
            writer_connections=RUST_CONNECTIONS,
            reader_connections=RUST_CONNECTIONS,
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
            writer_connections=RUST_CONNECTIONS,
            reader_connections=RUST_CONNECTIONS,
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


def _rust_pool(ping: AsyncMock) -> MagicMock:
    return MagicMock(health_check=ping)


def _rust_failure(message: str, *, tls_rejected: bool = False) -> RustDatabaseFailure:
    failure: Final = RustDatabaseFailure(message)
    failure.unavailable = True
    failure.tls_rejected = tls_rejected
    return failure


@pytest.mark.asyncio
async def test_boot_refuses_an_unreachable_rust_pool(caplog: pytest.LogCaptureFixture) -> None:
    failure: Final = _rust_failure("database query failed: connection refused")
    database: Final = Database(prisma=_prisma(), native=_rust_pool(AsyncMock(side_effect=failure)))

    with (
        caplog.at_level(logging.ERROR, logger=verbose_proxy_logger.name),
        pytest.raises(RustDatabaseFailure) as refused,
    ):
        await refuse_unreachable(database, raise_unless_tolerated=_raise)
    assert refused.value is failure
    assert [record.getMessage() for record in caplog.records if "database pool" in record.getMessage()] == [
        f"The Rust database pool cannot reach the database, so operations on it would fail on first use. Cause: {failure}"
    ]


@pytest.mark.asyncio
async def test_boot_refuses_an_unreachable_prisma_pool_even_without_a_rust_pool() -> None:
    failure: Final = httpx.ConnectError("All connection attempts failed")
    prisma_only: Final = Database(prisma=_prisma(health_check=AsyncMock(side_effect=failure)), native=None)

    with pytest.raises(httpx.ConnectError) as refused:
        await refuse_unreachable(prisma_only, raise_unless_tolerated=_raise)

    assert refused.value is failure


@pytest.mark.asyncio
async def test_boot_retries_prisma_after_reconnecting_on_a_transport_error() -> None:
    prisma: Final = _prisma(health_check=AsyncMock(side_effect=[httpx.ConnectError("connection refused"), None]))
    database: Final = Database(prisma=prisma, native=None)
    raise_unless_tolerated: Final = MagicMock()

    await refuse_unreachable(database, raise_unless_tolerated=raise_unless_tolerated)

    raise_unless_tolerated.assert_not_called()
    prisma.attempt_db_reconnect.assert_awaited_once()
    assert prisma.health_check.await_count == 2


@pytest.mark.asyncio
async def test_boot_hands_every_unreachable_pool_to_the_caller() -> None:
    prisma_failure: Final = httpx.ConnectError("All connection attempts failed")
    rust_failure: Final = _rust_failure("database query failed: connection refused")
    database: Final = Database(
        prisma=_prisma(health_check=AsyncMock(side_effect=prisma_failure)),
        native=_rust_pool(AsyncMock(side_effect=rust_failure)),
    )
    raise_unless_tolerated: Final = MagicMock()

    await refuse_unreachable(database, raise_unless_tolerated=raise_unless_tolerated)

    assert [call.args for call in raise_unless_tolerated.call_args_list] == [(prisma_failure,), (rust_failure,)]


@pytest.mark.asyncio
async def test_boot_refuses_a_rust_pool_whose_tls_handshake_fails_even_when_outages_are_tolerated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rejected: Final = _rust_failure("database query failed: received fatal alert: HandshakeFailure", tls_rejected=True)
    database: Final = Database(prisma=_prisma(), native=_rust_pool(AsyncMock(side_effect=rejected)))

    with (
        caplog.at_level(logging.ERROR, logger=verbose_proxy_logger.name),
        pytest.raises(RustDatabaseFailure) as refused,
    ):
        await refuse_unreachable(database, raise_unless_tolerated=lambda _: None)

    assert refused.value is rejected
    assert any("failed its TLS handshake" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_boot_gives_up_on_a_ping_that_outlasts_its_deadline() -> None:
    database: Final = Database(prisma=_prisma(), native=_rust_pool(AsyncMock()))

    with pytest.raises(DBLookupDeadlineExceeded):
        await refuse_unreachable(database, raise_unless_tolerated=_raise, round_trip_seconds=0.0)


@pytest.mark.asyncio
async def test_boot_has_nothing_to_refuse_when_every_pool_answers() -> None:
    both: Final = Database(prisma=_prisma(), native=_rust_pool(AsyncMock()))
    raise_unless_tolerated: Final = MagicMock()

    await refuse_unreachable(both, raise_unless_tolerated=raise_unless_tolerated)
    await refuse_unreachable(None, raise_unless_tolerated=raise_unless_tolerated)

    raise_unless_tolerated.assert_not_called()


@pytest.mark.asyncio
async def test_the_prisma_and_rust_pings_run_together() -> None:
    rust_answered: Final = asyncio.Event()

    async def prisma_ping() -> None:
        await asyncio.wait_for(rust_answered.wait(), timeout=1)

    async def rust_ping() -> None:
        rust_answered.set()

    database: Final = Database(
        prisma=_prisma(health_check=AsyncMock(side_effect=prisma_ping)),
        native=_rust_pool(AsyncMock(side_effect=rust_ping)),
    )

    assert await database.unreachable_pools(round_trip_seconds=2) == ()
