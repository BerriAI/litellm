import asyncio
import importlib.resources
import json
import logging
import os
import signal
import sys
import urllib.parse
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Final, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
import time_machine
from fastapi.testclient import TestClient


from litellm._logging import verbose_proxy_logger
from litellm.proxy.db.prisma_client import (
    PrismaManager,
    PrismaWrapper,
    _PrismaDrainTracker,
    _TrackedPrismaEngine,
    should_update_prisma_schema,
)


@pytest.fixture(autouse=True)
def mock_prisma_binary():
    """Mock prisma.Prisma to avoid requiring generated Prisma binaries for unit tests."""
    mock_module = MagicMock()
    with patch.dict(sys.modules, {"prisma": mock_module}):
        yield mock_module


def test_should_update_prisma_schema(monkeypatch):
    # CASE 1: Environment variable behavior
    # When DISABLE_SCHEMA_UPDATE is not set -> should update
    monkeypatch.setenv("DISABLE_SCHEMA_UPDATE", None)
    assert should_update_prisma_schema() == True

    # When DISABLE_SCHEMA_UPDATE="true" -> should not update
    monkeypatch.setenv("DISABLE_SCHEMA_UPDATE", "true")
    assert should_update_prisma_schema() == False

    # When DISABLE_SCHEMA_UPDATE="false" -> should update
    monkeypatch.setenv("DISABLE_SCHEMA_UPDATE", "false")
    assert should_update_prisma_schema() == True

    # CASE 2: Explicit parameter behavior (overrides env var)
    monkeypatch.setenv("DISABLE_SCHEMA_UPDATE", None)
    assert should_update_prisma_schema(True) == False  # Param True -> should not update

    monkeypatch.setenv("DISABLE_SCHEMA_UPDATE", None)  # Set env var opposite to param
    assert should_update_prisma_schema(False) == True  # Param False -> should update


@pytest.mark.asyncio
async def test_recreate_prisma_client_kills_old_engine_on_disconnect_failure(
    mock_prisma_binary,
):
    """When disconnect() fails, recreate_prisma_client must SIGTERM/SIGKILL the old engine PID."""
    mock_prisma = AsyncMock()
    mock_prisma.disconnect.side_effect = Exception("engine hung")
    mock_prisma.is_connected = MagicMock(return_value=True)

    # Simulate engine subprocess with a known PID
    mock_engine = MagicMock()
    mock_engine.process.pid = 12345
    mock_prisma._engine = mock_engine

    wrapper = PrismaWrapper(original_prisma=mock_prisma, iam_token_db_auth=False)

    # Configure the mock Prisma constructor
    mock_new_prisma = AsyncMock()
    mock_prisma_binary.Prisma.return_value = mock_new_prisma

    with (
        patch("os.kill") as mock_kill,
        patch("asyncio.sleep", new_callable=AsyncMock),
    ):
        await wrapper.recreate_prisma_client("postgresql://new")

    # Verify old engine was killed
    mock_kill.assert_any_call(12345, signal.SIGTERM)
    # Verify new client was created and connected
    mock_new_prisma.connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_recreate_prisma_client_skips_kill_on_successful_disconnect(
    mock_prisma_binary,
):
    """When disconnect() succeeds, no kill should be attempted."""
    mock_prisma = AsyncMock()
    mock_prisma.is_connected = MagicMock(return_value=True)
    mock_prisma.disconnect.return_value = None

    wrapper = PrismaWrapper(original_prisma=mock_prisma, iam_token_db_auth=False)

    mock_new_prisma = AsyncMock()
    mock_prisma_binary.Prisma.return_value = mock_new_prisma

    with patch("os.kill") as mock_kill:
        await wrapper.recreate_prisma_client("postgresql://new")

    mock_kill.assert_not_called()
    mock_new_prisma.connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_recreate_prisma_client_handles_missing_engine_pid(
    mock_prisma_binary,
):
    """When engine PID is unavailable (no _engine attr), kill is skipped gracefully."""
    mock_prisma = AsyncMock()
    mock_prisma.is_connected = MagicMock(return_value=True)
    mock_prisma.disconnect.side_effect = Exception("engine hung")
    mock_prisma._engine = None  # No engine subprocess

    wrapper = PrismaWrapper(original_prisma=mock_prisma, iam_token_db_auth=False)

    mock_new_prisma = AsyncMock()
    mock_prisma_binary.Prisma.return_value = mock_new_prisma

    with (
        patch("os.kill") as mock_kill,
        patch("asyncio.sleep", new_callable=AsyncMock),
    ):
        await wrapper.recreate_prisma_client("postgresql://new")

    mock_kill.assert_not_called()  # PID was 0, kill skipped
    mock_new_prisma.connect.assert_awaited_once()


def test_get_engine_pid_returns_zero_for_disconnected_client(disconnected_prisma):
    """A disconnected client must read as "no engine" instead of raising,
    otherwise the reconnect path can never recover."""
    wrapper = PrismaWrapper(original_prisma=disconnected_prisma, iam_token_db_auth=False)

    assert wrapper._get_engine_pid() == 0


@pytest.mark.asyncio
async def test_recreate_prisma_client_recovers_from_disconnected_client(mock_prisma_binary, disconnected_prisma):
    """recreate_prisma_client must still build a replacement client when the
    current one is disconnected."""
    wrapper = PrismaWrapper(original_prisma=disconnected_prisma, iam_token_db_auth=False)

    mock_new_prisma = AsyncMock()
    mock_prisma_binary.Prisma.return_value = mock_new_prisma

    with patch("os.kill") as mock_kill:
        result = await wrapper.recreate_prisma_client("postgresql://new")

    assert result is True
    mock_kill.assert_not_called()
    assert wrapper._original_prisma is mock_new_prisma
    mock_new_prisma.connect.assert_awaited_once()


DB_PUSH_ARGV = ["db", "push", "--accept-data-loss", "--skip-generate"]
ENVIRONMENT_VARIABLES_REVISION_TRIGGER_ARGV = [
    "db",
    "execute",
    "--schema",
    "schema.prisma",
    "--file",
    str(
        importlib.resources.files("litellm_proxy_extras")
        / "migrations"
        / "20261015120000_add_environment_variables_revision_trigger"
        / "migration.sql"
    ),
]
MEMORY_OWNER_DELETION_TRIGGERS_ARGV = [
    "db",
    "execute",
    "--schema",
    str(importlib.resources.files("litellm_proxy_extras") / "schema.prisma"),
    "--file",
    str(
        importlib.resources.files("litellm_proxy_extras")
        / "migrations"
        / "20261221010000_memory_owner_deletion"
        / "migration.sql"
    ),
]
POST_PUSH_TRIGGER_ARGVS = [ENVIRONMENT_VARIABLES_REVISION_TRIGGER_ARGV, MEMORY_OWNER_DELETION_TRIGGERS_ARGV]


def test_db_push_applies_replica_identity_full_when_requested(monkeypatch, fake_prisma_cli, unset_database_url):
    """`prisma db push` bypasses litellm-proxy-extras, so it needs its own call
    into the opt-in REPLICA IDENTITY FULL step."""
    from litellm.proxy.db.prisma_client import PrismaManager
    from litellm_proxy_extras.replica_identity import REPLICA_IDENTITY_FULL_ENV_VAR
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    monkeypatch.setenv(REPLICA_IDENTITY_FULL_ENV_VAR, "true")
    applied = []
    monkeypatch.setattr(
        ProxyExtrasDBManager,
        "apply_replica_identity_full_if_requested",
        staticmethod(lambda: applied.append(True)),
    )

    assert PrismaManager.setup_database(use_migrate=False) is True

    assert fake_prisma_cli.calls == [DB_PUSH_ARGV, *POST_PUSH_TRIGGER_ARGVS]
    assert applied == [True]


def test_db_push_is_rejected_when_spend_logs_is_partitioned(monkeypatch, fake_prisma_cli, unset_database_url):
    """A doc-partitioned LiteLLM_SpendLogs makes `prisma db push` rewrite the
    primary key back to ("request_id"), which Postgres rejects; the guard must
    fail fast with guidance instead of running the push."""
    from litellm.proxy.db.prisma_client import PrismaManager
    from litellm_proxy_extras.utils import (
        PARTITIONED_SPEND_LOGS_PUSH_ERROR,
        ProxyExtrasDBManager,
    )

    monkeypatch.setattr(ProxyExtrasDBManager, "spend_logs_is_partitioned", staticmethod(lambda: True))
    with pytest.raises(RuntimeError) as err:
        PrismaManager.setup_database(use_migrate=False)

    assert str(err.value) == PARTITIONED_SPEND_LOGS_PUSH_ERROR
    assert fake_prisma_cli.calls == []


def test_db_push_proceeds_when_spend_logs_is_not_partitioned(monkeypatch, fake_prisma_cli, unset_database_url):
    from litellm.proxy.db.prisma_client import PrismaManager
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    monkeypatch.setattr(ProxyExtrasDBManager, "spend_logs_is_partitioned", staticmethod(lambda: False))
    assert PrismaManager.setup_database(use_migrate=False) is True

    assert fake_prisma_cli.calls == [DB_PUSH_ARGV, *POST_PUSH_TRIGGER_ARGVS]


def test_db_push_installs_memory_owner_deletion_triggers(fake_prisma_cli, unset_database_url):
    """`prisma db push` never runs migrations, so without this step a gateway
    started with --use_prisma_db_push keeps a deleted owner's memory notes and a
    recreated owner with the same ID can read them."""
    from litellm.proxy.db.prisma_client import PrismaManager

    assert PrismaManager.setup_database(use_migrate=False) is True

    assert MEMORY_OWNER_DELETION_TRIGGERS_ARGV in fake_prisma_cli.calls


def test_db_push_fails_when_memory_owner_deletion_triggers_cannot_install(
    monkeypatch, fake_prisma_cli, unset_database_url
):
    """Without the triggers a recreated owner with the same ID can read the deleted
    owner's notes, so a failed install must fail setup instead of reporting success."""
    from litellm.proxy.db.prisma_client import PrismaManager

    monkeypatch.setenv("FAKE_PRISMA_FAIL_MATCH", "memory_owner_deletion")

    assert PrismaManager.setup_database(use_migrate=False) is False


def _entra_jwt(expires_in_seconds: int) -> str:
    """A JWT shaped like a real Entra access token, expiring ``expires_in_seconds`` from now."""
    import base64
    from datetime import datetime, timedelta, timezone

    exp = int((datetime.now(tz=timezone.utc) + timedelta(seconds=expires_in_seconds)).timestamp())
    payload = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).rstrip(b"=").decode()
    return f"aGVhZGVy.{payload}.c2ln"


@pytest.fixture
def azure_env(monkeypatch, unset_database_url):
    monkeypatch.setenv("DATABASE_HOST", "pg.postgres.database.azure.com")
    monkeypatch.setenv("DATABASE_PORT", "5432")
    monkeypatch.setenv("DATABASE_USER", "litellm@contoso.onmicrosoft.com")
    monkeypatch.setenv("DATABASE_NAME", "litellm_db")


def _azure_wrapper(token: str, **kwargs):
    from litellm.proxy.db.token_auth import AzureEntraTokenAuth

    return PrismaWrapper(
        original_prisma=MagicMock(),
        token_auth=AzureEntraTokenAuth(token_provider=lambda: token),
        **kwargs,
    )


def test_azure_entra_mint_writes_an_encoded_url_into_the_db_url_env_var(azure_env):
    """The UPN user and the JWT both have to survive being embedded in a URL."""
    token = _entra_jwt(3600)
    wrapper = _azure_wrapper(token)

    db_url = wrapper.get_rds_iam_token()

    assert db_url == (
        f"postgresql://litellm%40contoso.onmicrosoft.com:{urllib.parse.quote(token, safe='')}"
        "@pg.postgres.database.azure.com:5432/litellm_db"
    )
    assert os.environ["DATABASE_URL"] == db_url


@pytest.mark.parametrize(
    ("previous_query", "expected_query"),
    [
        ("max_idle_connection_lifetime=60", {"max_idle_connection_lifetime": ["60"]}),
        (
            "connection_limit=20&pgbouncer=true&max_idle_connection_lifetime=45",
            {"connection_limit": ["20"], "pgbouncer": ["true"], "max_idle_connection_lifetime": ["45"]},
        ),
        (
            "sslmode=require&sslcert=/certs/root.pem&sslaccept=strict&schema=tenant",
            {"sslmode": ["require"], "sslcert": ["/certs/root.pem"], "sslaccept": ["strict"]},
        ),
    ],
)
def test_token_refresh_keeps_the_connection_params_of_the_url_it_replaces(
    azure_env, monkeypatch, previous_query, expected_query
):
    old_token = _entra_jwt(60)
    monkeypatch.setenv(
        "DATABASE_URL",
        f"postgresql://litellm%40contoso.onmicrosoft.com:{urllib.parse.quote(old_token, safe='')}"
        f"@pg.postgres.database.azure.com:5432/litellm_db?{previous_query}",
    )
    new_token = _entra_jwt(3600)

    db_url = _azure_wrapper(new_token).get_rds_iam_token()

    assert db_url is not None
    assert os.environ["DATABASE_URL"] == db_url
    assert urllib.parse.quote(new_token, safe="") in db_url
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(db_url).query) == expected_query


def test_token_refresh_keeps_the_reader_url_params_separate_from_the_writer(azure_env, monkeypatch):
    from litellm.proxy.db.token_auth import IAMEndpoint

    monkeypatch.setenv("DATABASE_URL", "postgresql://w:t@pg:5432/litellm_db?max_idle_connection_lifetime=45")
    monkeypatch.setenv(
        "DATABASE_URL_READ_REPLICA", "postgresql://r:t@replica:5432/litellm_db?max_idle_connection_lifetime=60"
    )
    reader = _azure_wrapper(
        _entra_jwt(3600),
        db_url_env_var="DATABASE_URL_READ_REPLICA",
        iam_endpoint=IAMEndpoint(host="replica", port="5432", user="r", name="litellm_db", schema=None),
    )

    reader_url = reader.get_rds_iam_token()

    assert reader_url is not None
    assert reader_url.startswith("postgresql://r:")
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(reader_url).query) == {"max_idle_connection_lifetime": ["60"]}
    assert os.environ["DATABASE_URL"].endswith("?max_idle_connection_lifetime=45")


@pytest.fixture
def frozen_clock() -> Iterator[time_machine.Coordinates]:
    with time_machine.travel("2026-07-15T10:17:00Z", tick=False) as traveller:
        yield traveller


def _db_url_with_token(token: str, query: str = "") -> str:
    return f"postgresql://u:{urllib.parse.quote(token, safe='')}@pg.postgres.database.azure.com:5432/litellm_db{query}"


def _entra_minted_db_url(token: str, query: str = "") -> str:
    return (
        f"postgresql://litellm%40contoso.onmicrosoft.com:{urllib.parse.quote(token, safe='')}"
        f"@pg.postgres.database.azure.com:5432/litellm_db{query}"
    )


def _record_db_url_at_connect(wrapper: PrismaWrapper) -> list[str | None]:
    seen: Final[list[str | None]] = []

    async def _connect() -> None:
        seen.append(os.environ.get("DATABASE_URL"))

    wrapper._original_prisma.connect = _connect
    return seen


@contextmanager
def _capturing_proxy_logs(caplog: pytest.LogCaptureFixture, level: int) -> Iterator[None]:
    verbose_proxy_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(level, logger=verbose_proxy_logger.name):
            yield
    finally:
        verbose_proxy_logger.removeHandler(caplog.handler)


@pytest.mark.asyncio
async def test_respawned_worker_connects_with_a_fresh_token_instead_of_the_inherited_one(
    azure_env: None, frozen_clock: time_machine.Coordinates, monkeypatch: pytest.MonkeyPatch
) -> None:
    """uvicorn respawns workers from the parent process, whose env still holds the URL
    the CLI minted at container start. Once that token expires the new worker's first
    connect is refused with P1010 (issue #49963)."""
    monkeypatch.setenv("DATABASE_URL", _db_url_with_token(_entra_jwt(-60), "?connection_limit=10"))
    new_token: Final = _entra_jwt(3600)
    wrapper: Final = _azure_wrapper(new_token)
    seen: Final = _record_db_url_at_connect(wrapper)

    await wrapper.connect()

    assert seen == [_entra_minted_db_url(new_token, "?connection_limit=10")], (
        f"connected with {seen}, not a fresh token carrying the inherited URL's params"
    )


@pytest.mark.asyncio
async def test_respawned_worker_connecting_logs_no_expired_token_warning(
    azure_env: None,
    frozen_clock: time_machine.Coordinates,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from litellm.proxy.utils import PrismaClient

    client: Final = PrismaClient(
        database_url="postgresql://user:pass@localhost:5432/db",
        proxy_logging_obj=MagicMock(failure_handler=AsyncMock()),
    )
    monkeypatch.setenv("DATABASE_URL", _db_url_with_token(_entra_jwt(-60)))
    wrapper: Final = _azure_wrapper(_entra_jwt(3600))
    wrapper._original_prisma.is_connected = Mock(return_value=False)
    _record_db_url_at_connect(wrapper)
    client.db = wrapper

    with _capturing_proxy_logs(caplog, logging.WARNING):
        await client.connect()
        await asyncio.sleep(0)

    warnings: Final = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings == [], warnings


async def _main_client_left_on_a_stale_token_by_a_second_client(mock_prisma_binary: MagicMock) -> PrismaWrapper:
    """POST /global/spend/refresh connects a second client inside a running worker. When the main
    client's own mint has been failing, that connect writes a fresh token into DATABASE_URL while
    the main engine still holds the expired one."""
    from litellm.proxy.db.token_auth import AzureEntraTokenAuth

    mint_attempts: Final[list[str]] = []

    def _entra_recovers_after_one_failure() -> str:
        mint_attempts.append("mint")
        if len(mint_attempts) == 1:
            raise RuntimeError("IMDS unreachable")
        return _entra_jwt(3600)

    main: Final = PrismaWrapper(
        original_prisma=MagicMock(), token_auth=AzureEntraTokenAuth(token_provider=_entra_recovers_after_one_failure)
    )
    _record_db_url_at_connect(main)
    await main.connect()
    second: Final = _azure_wrapper(_entra_jwt(3600))
    _record_db_url_at_connect(second)
    await second.connect()
    mock_prisma_binary.Prisma.return_value = MagicMock(connect=AsyncMock())
    return main


@pytest.mark.asyncio
async def test_refresh_loop_still_replaces_the_main_engine_after_a_second_client_minted(
    azure_env: None,
    frozen_clock: time_machine.Coordinates,
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_binary: MagicMock,
) -> None:
    monkeypatch.setenv("DATABASE_URL", _db_url_with_token(_entra_jwt(-60)))
    main: Final = await _main_client_left_on_a_stale_token_by_a_second_client(mock_prisma_binary)
    sleeps: Final[list[float]] = []

    async def _record_sleep_then_stop(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) > 1:
            raise asyncio.CancelledError

    with patch("asyncio.sleep", _record_sleep_then_stop):
        await main._token_refresh_loop()

    assert sleeps == [
        PrismaWrapper.TOKEN_REFRESH_MIN_SLEEP_SECONDS,
        3600 - PrismaWrapper.TOKEN_REFRESH_BUFFER_SECONDS,
    ], f"expected a short retry and then a sleep off the new token, slept {sleeps}"
    assert main._original_prisma is mock_prisma_binary.Prisma.return_value, "the main engine kept its expired token"


@pytest.mark.asyncio
async def test_query_on_the_main_client_still_refreshes_its_engine_after_a_second_client_minted(
    azure_env: None,
    frozen_clock: time_machine.Coordinates,
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_binary: MagicMock,
) -> None:
    monkeypatch.setenv("DATABASE_URL", _db_url_with_token(_entra_jwt(-60)))
    main: Final = await _main_client_left_on_a_stale_token_by_a_second_client(mock_prisma_binary)

    _ = main.litellm_usertable
    refreshes: Final = [
        task
        for task in asyncio.all_tasks()
        if getattr(task.get_coro(), "__qualname__", "") == "PrismaWrapper._safe_refresh_token"
    ]
    await asyncio.gather(*refreshes)

    assert main._original_prisma is mock_prisma_binary.Prisma.return_value, "the main engine kept its expired token"


async def _wrapper_connected_on_a_token_that_then_nears_expiry(
    frozen_clock: time_machine.Coordinates, monkeypatch: pytest.MonkeyPatch, mock_prisma_binary: MagicMock
) -> PrismaWrapper:
    monkeypatch.setenv("DATABASE_URL", _db_url_with_token(_entra_jwt(3600)))
    wrapper: Final = _azure_wrapper(_entra_jwt(3500 + 3600))
    _record_db_url_at_connect(wrapper)
    await wrapper.connect()
    mock_prisma_binary.Prisma.return_value = MagicMock(connect=AsyncMock())
    frozen_clock.shift(3500)
    return wrapper


@pytest.mark.asyncio
async def test_a_refreshed_engine_schedules_its_next_refresh_off_its_new_token(
    azure_env: None,
    frozen_clock: time_machine.Coordinates,
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_binary: MagicMock,
) -> None:
    """Scheduling off the old engine's URL would replace the engine every 30 seconds."""
    wrapper: Final = await _wrapper_connected_on_a_token_that_then_nears_expiry(
        frozen_clock, monkeypatch, mock_prisma_binary
    )

    await wrapper._safe_refresh_token()

    next_refresh: Final = wrapper._calculate_seconds_until_refresh()
    assert next_refresh == 3600 - PrismaWrapper.TOKEN_REFRESH_BUFFER_SECONDS, (
        f"next refresh in {next_refresh}s, scheduled off the replaced engine's token"
    )


@pytest.mark.asyncio
async def test_a_recreated_engine_schedules_its_next_refresh_off_the_url_it_reconnected_with(
    azure_env: None,
    frozen_clock: time_machine.Coordinates,
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_binary: MagicMock,
) -> None:
    wrapper: Final = await _wrapper_connected_on_a_token_that_then_nears_expiry(
        frozen_clock, monkeypatch, mock_prisma_binary
    )
    fresh_url: Final = _db_url_with_token(_entra_jwt(3600))
    monkeypatch.setenv("DATABASE_URL", fresh_url)

    await wrapper.recreate_prisma_client(fresh_url)

    next_refresh: Final = wrapper._calculate_seconds_until_refresh()
    assert next_refresh == 3600 - PrismaWrapper.TOKEN_REFRESH_BUFFER_SECONDS, (
        f"next refresh in {next_refresh}s, scheduled off the replaced engine's token"
    )


@pytest.mark.asyncio
async def test_connect_keeps_a_token_with_runway_left(
    azure_env: None, frozen_clock: time_machine.Coordinates, monkeypatch: pytest.MonkeyPatch
) -> None:
    inherited: Final = _db_url_with_token(_entra_jwt(3600))
    monkeypatch.setenv("DATABASE_URL", inherited)
    wrapper: Final = _azure_wrapper(_entra_jwt(7200))
    seen: Final = _record_db_url_at_connect(wrapper)

    await wrapper.connect()

    assert seen == [inherited], seen


@pytest.mark.asyncio
async def test_connect_mints_a_new_token_when_the_inherited_one_is_about_to_expire(
    azure_env: None, frozen_clock: time_machine.Coordinates, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", _db_url_with_token(_entra_jwt(60)))
    new_token: Final = _entra_jwt(3600)
    wrapper: Final = _azure_wrapper(new_token)
    seen: Final = _record_db_url_at_connect(wrapper)

    await wrapper.connect()

    assert seen == [_entra_minted_db_url(new_token)], f"connected with {seen}, not the fresh token"


@pytest.mark.asyncio
async def test_connect_still_tries_the_inherited_url_when_the_mint_fails(
    azure_env: None, frozen_clock: time_machine.Coordinates, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.db.token_auth import AzureEntraTokenAuth

    inherited: Final = _db_url_with_token(_entra_jwt(-60))
    monkeypatch.setenv("DATABASE_URL", inherited)

    def _entra_is_down() -> str:
        raise RuntimeError("IMDS unreachable")

    wrapper: Final = PrismaWrapper(
        original_prisma=MagicMock(), token_auth=AzureEntraTokenAuth(token_provider=_entra_is_down)
    )
    seen: Final = _record_db_url_at_connect(wrapper)

    await wrapper.connect()

    assert seen == [inherited], seen


@pytest.mark.asyncio
async def test_connect_leaves_the_reader_url_to_its_own_mint(
    azure_env: None, frozen_clock: time_machine.Coordinates, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.db.token_auth import IAMEndpoint

    pinned: Final = _db_url_with_token(_entra_jwt(-60))
    monkeypatch.setenv("DATABASE_URL_READ_REPLICA", pinned)
    reader: Final = _azure_wrapper(
        _entra_jwt(3600),
        db_url_env_var="DATABASE_URL_READ_REPLICA",
        iam_endpoint=IAMEndpoint(host="replica", port="5432", user="r", name="litellm_db", schema=None),
        recreate_uses_datasource=True,
    )
    _record_db_url_at_connect(reader)

    await reader.connect()

    assert os.environ["DATABASE_URL_READ_REPLICA"] == pinned, "the writer's pre-connect mint rewrote the reader URL"


@pytest.mark.asyncio
async def test_connect_leaves_a_password_database_url_alone_and_logs_no_token_mint(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    password_url: Final = "postgresql://u:hunter2@pg:5432/litellm_db"
    monkeypatch.setenv("DATABASE_URL", password_url)
    wrapper: Final = PrismaWrapper(original_prisma=MagicMock())
    seen: Final = _record_db_url_at_connect(wrapper)

    with _capturing_proxy_logs(caplog, logging.INFO):
        await wrapper.connect()

    assert seen == [password_url], seen
    logged: Final = [r.getMessage() for r in caplog.records]
    assert logged == [], f"a password connect mints no token, yet logged {logged}"


def test_azure_entra_refresh_is_scheduled_off_the_jwt_expiry(azure_env):
    """Without reading `exp` this falls back to a fixed 600s interval, which silently
    outlives a token and breaks every reconnect after it lapses (issue #29661)."""
    wrapper = _azure_wrapper(_entra_jwt(3600))
    wrapper.get_rds_iam_token()

    seconds = wrapper._calculate_seconds_until_refresh()

    expected = 3600 - PrismaWrapper.TOKEN_REFRESH_BUFFER_SECONDS
    assert seconds != PrismaWrapper.FALLBACK_REFRESH_INTERVAL_SECONDS
    assert expected - 5 <= seconds <= expected


def test_a_token_whose_expiry_never_advances_cannot_spin_the_refresh_loop(azure_env):
    """azure-identity hands back its cached token when a renewal attempt fails inside its
    own window, so a transient Entra or IMDS problem in the last 3 minutes of a token
    yields a successful refresh whose `exp` has not moved. With no floor on the sleep the
    loop then re-mints and recreates the query engine on every pass, with nothing in
    between, for as long as Entra stays sick."""
    wrapper = _azure_wrapper(_entra_jwt(60))
    wrapper.get_rds_iam_token()
    first = wrapper._calculate_seconds_until_refresh()

    wrapper.get_rds_iam_token()
    second = wrapper._calculate_seconds_until_refresh()

    assert first == second == PrismaWrapper.TOKEN_REFRESH_MIN_SLEEP_SECONDS


def test_azure_entra_token_expiry_is_detected(azure_env):
    wrapper = _azure_wrapper(_entra_jwt(3600))
    fresh_url = wrapper.get_rds_iam_token()
    expired_url = _azure_wrapper(_entra_jwt(-1)).get_rds_iam_token()

    assert wrapper.is_token_expired(fresh_url) is False
    assert wrapper.is_token_expired(expired_url) is True


@pytest.mark.asyncio
async def test_azure_entra_strategy_starts_the_refresh_task(azure_env):
    """The refresh loop is gated on the legacy boolean, so an Azure strategy has to
    get past that gate; a password-auth wrapper still must not start a task."""
    wrapper = _azure_wrapper(_entra_jwt(3600))
    wrapper.get_rds_iam_token()
    password_wrapper = PrismaWrapper(original_prisma=MagicMock())

    await wrapper.start_token_refresh_task()
    await password_wrapper.start_token_refresh_task()
    try:
        assert wrapper._token_refresh_task is not None
        assert not wrapper._token_refresh_task.done()
        assert password_wrapper._token_refresh_task is None
    finally:
        await wrapper.stop_token_refresh_task()


def test_azure_entra_strategy_reads_as_token_auth_enabled(azure_env):
    """`routing_prisma_wrapper` gates the reader's refresh on this flag, so an Azure
    reader has to answer True to it."""
    wrapper = _azure_wrapper(_entra_jwt(3600))

    assert wrapper.iam_token_db_auth is True
    assert wrapper.token_label == "Azure Entra token"


def test_the_token_strategy_cannot_be_swapped_after_construction(azure_env):
    """Assigning the legacy boolean used to replace a configured Entra strategy with the
    RDS one, which points boto at an Azure host."""
    wrapper = _azure_wrapper(_entra_jwt(3600))

    with pytest.raises(AttributeError):
        wrapper.iam_token_db_auth = True


def test_minting_without_the_database_env_vars_names_them(azure_env, monkeypatch):
    """A blank host used to produce `postgresql://:<token>@:5432/`, which fails deep
    inside Prisma instead of at the misconfiguration."""
    monkeypatch.delenv("DATABASE_HOST")
    wrapper = _azure_wrapper(_entra_jwt(3600))

    with pytest.raises(RuntimeError, match="DATABASE_HOST"):
        wrapper.get_rds_iam_token()


@pytest.mark.timeout(45)
def test_db_push_timeout_takes_its_process_tree_with_it(fake_prisma_cli, unset_database_url, monkeypatch):
    """
    A timed-out `db push` used to leave Node and the schema engine writing the schema,
    so the next attempt pushed into a database the abandoned one was still mutating.
    """
    monkeypatch.delenv("LITELLM_SET_REPLICA_IDENTITY_FULL", raising=False)
    monkeypatch.setenv("FAKE_PRISMA_HANG_FIRST", "1")

    assert PrismaManager.setup_database(use_migrate=False) is True
    assert fake_prisma_cli.calls == [DB_PUSH_ARGV, DB_PUSH_ARGV, *POST_PUSH_TRIGGER_ARGVS]
    assert fake_prisma_cli.grandchild_is_gone(within_seconds=5)


def test_db_push_without_the_prisma_runner_fails_the_migration_instead_of_crashing_boot(
    fake_prisma_cli, unset_database_url, monkeypatch
):
    """
    An ImportError out of setup_database escapes the caller's RuntimeError handler and
    kills boot with a traceback instead of the failed-setup message and exit code.
    """
    monkeypatch.setitem(sys.modules, "litellm_proxy_extras.prisma_toolchain", None)

    assert PrismaManager.setup_database(use_migrate=False) is False
    assert fake_prisma_cli.calls == []


@pytest.mark.parametrize(
    ("run", "outcome"),
    (
        (PrismaManager.build_request_log_indexes, False),
        (PrismaManager.start_request_log_index_build, None),
    ),
    ids=("wait-for-the-build", "start-the-build"),
)
def test_without_proxy_extras_the_index_build_reports_failure_instead_of_raising(monkeypatch, run, outcome):
    """The migration job exits non-zero and a serving proxy keeps booting when the extras
    package that owns the index build is not installed."""
    monkeypatch.setitem(sys.modules, "litellm_proxy_extras.utils", None)

    assert run() is outcome


class _SlowEngine:
    """Engine double whose requests only answer once the test lets them, recording what the engine saw."""

    def __init__(self) -> None:
        self.gates: dict[str, asyncio.Event] = {}  # mutable-ok: one gate per request the test lets through
        self.queries_finished = 0
        self.requests_cancelled = 0
        self.rolled_back: list[str] = []  # mutable-ok: test records
        self.process = object()

    def gate(self, request: str) -> asyncio.Event:
        return self.gates.setdefault(request, asyncio.Event())

    async def _answer_once_released(self, request: str) -> None:
        try:
            await self.gate(request).wait()
        except asyncio.CancelledError:
            self.requests_cancelled += 1
            raise

    async def query(self, content: str, *, tx_id: str | None) -> object:
        await self._answer_once_released(content)
        self.queries_finished += 1
        return {"content": content, "tx_id": tx_id}

    async def start_transaction(self, *, content: str) -> str:
        await self._answer_once_released("start")
        return "tx-opened-after-caller-left"

    async def commit_transaction(self, tx_id: str) -> None:
        raise AssertionError(f"unexpected commit of {tx_id}")

    async def rollback_transaction(self, tx_id: str) -> None:
        self.rolled_back.append(tx_id)


def _tracked(engine: _SlowEngine) -> tuple[_TrackedPrismaEngine, _PrismaDrainTracker]:
    tracker: Final = _PrismaDrainTracker()
    return _TrackedPrismaEngine(cast(Any, engine), tracker), tracker


@pytest.mark.asyncio
async def test_cancelling_a_query_caller_lets_the_engine_finish_the_statement() -> None:
    engine: Final = _SlowEngine()
    tracked, tracker = _tracked(engine)
    caller: Final = asyncio.create_task(tracked.query("x", tx_id=None))
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    drained: Final = asyncio.create_task(tracker.wait_until_drained())
    await asyncio.sleep(0)
    assert engine.requests_cancelled == 0
    assert not drained.done()
    engine.gate("x").set()
    await asyncio.wait_for(drained, timeout=1)
    assert engine.queries_finished == 1


@pytest.mark.asyncio
async def test_transaction_opened_after_its_caller_was_cancelled_is_rolled_back() -> None:
    engine: Final = _SlowEngine()
    tracked, tracker = _tracked(engine)
    caller: Final = asyncio.create_task(tracked.start_transaction(content="{}"))
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    engine.gate("start").set()
    await asyncio.wait_for(tracker.wait_until_drained(), timeout=1)
    assert engine.requests_cancelled == 0
    assert engine.rolled_back == ["tx-opened-after-caller-left"]


@pytest.mark.asyncio
async def test_a_query_issued_while_the_last_one_finishes_keeps_the_engine_drain_open() -> None:
    engine: Final = _SlowEngine()
    tracked, tracker = _tracked(engine)
    first: Final = asyncio.create_task(tracked.query("first", tx_id=None))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    drained: Final = asyncio.create_task(tracker.wait_until_drained())
    await asyncio.sleep(0)
    second: Final = asyncio.create_task(tracked.query("second", tx_id=None))
    engine.gate("first").set()
    await first
    await asyncio.sleep(0)
    assert not drained.done()
    engine.gate("second").set()
    await second
    await asyncio.wait_for(drained, timeout=1)
    assert engine.queries_finished == 2


def test_migration_dry_run_summary_without_migrations_has_nothing_to_dry_run(unset_database_url):
    """`prisma db push` applies no migration files, so the dry run reports that instead of connecting."""
    from litellm.proxy.db.prisma_client import PrismaManager

    assert PrismaManager.migration_dry_run_summary(use_migrate=False) == (
        True,
        "The schema is pushed rather than migrated, there is nothing to dry-run.",
    )


def test_migration_dry_run_summary_needs_database_url(unset_database_url):
    from litellm.proxy.db.prisma_client import PrismaManager

    assert PrismaManager.migration_dry_run_summary(use_migrate=True) == (False, "DATABASE_URL is not set.")


@pytest.mark.asyncio
async def test_getattr_deduplicates_fallback_refresh_and_cools_down_after_enomem(
    azure_env: None,
    frozen_clock: time_machine.Coordinates,
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_binary: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Issue #61012: once a token expires, repeated __getattr__ calls must not storm
    concurrent refresh tasks or leak unretrieved task exceptions after ENOMEM."""
    import errno

    import litellm.proxy.db.prisma_client as prisma_client_mod

    monotonic_now = 100.0
    monkeypatch.setattr(prisma_client_mod.time, "monotonic", lambda: monotonic_now)

    expired_url: Final = _db_url_with_token(_entra_jwt(-60))
    monkeypatch.setenv("DATABASE_URL", expired_url)
    wrapper: Final = _azure_wrapper(_entra_jwt(3600))
    wrapper._engine_db_url = expired_url

    release_connect: Final = asyncio.Event()

    async def _failing_connect() -> None:
        await release_connect.wait()
        raise OSError(errno.ENOMEM, "Cannot allocate memory")

    failing_replacement: Final = MagicMock(
        connect=AsyncMock(side_effect=_failing_connect),
        disconnect=AsyncMock(),
        is_connected=MagicMock(return_value=False),
    )
    mock_prisma_binary.Prisma.return_value = failing_replacement

    with _capturing_proxy_logs(caplog, logging.ERROR):
        for _ in range(5):
            _ = wrapper.litellm_usertable

        in_flight: Final = [
            task
            for task in asyncio.all_tasks()
            if getattr(task.get_coro(), "__qualname__", "") == "PrismaWrapper._safe_refresh_token"
        ]
        assert len(in_flight) == 1
        assert wrapper._fallback_refresh_task is in_flight[0]

        release_connect.set()
        results: Final = await asyncio.gather(*in_flight, return_exceptions=True)
        await asyncio.sleep(0)

    assert len(results) == 1
    assert isinstance(results[0], OSError)
    assert results[0].errno == errno.ENOMEM
    assert wrapper._fallback_refresh_task is None
    assert wrapper._last_refresh_failure_monotonic == 100.0
    assert any("Fallback Azure Entra token refresh task failed" in r.getMessage() for r in caplog.records)

    # Inside the failure cooldown window, attribute access must not spawn another task.
    _ = wrapper.litellm_usertable
    assert wrapper._fallback_refresh_task is None

    # Once cooldown passes and memory pressure clears, the next access schedules recovery.
    monotonic_now = 100.0 + PrismaWrapper.TOKEN_REFRESH_MIN_SLEEP_SECONDS + 1.0
    healthy_replacement: Final = MagicMock(
        connect=AsyncMock(),
        disconnect=AsyncMock(),
        is_connected=MagicMock(return_value=False),
    )
    mock_prisma_binary.Prisma.return_value = healthy_replacement

    _ = wrapper.litellm_usertable
    recovery_task: Final = wrapper._fallback_refresh_task
    assert recovery_task is not None
    await recovery_task
    await asyncio.sleep(0)

    assert wrapper._original_prisma is healthy_replacement
    assert wrapper._fallback_refresh_task is None
    assert wrapper._last_refresh_failure_monotonic is None


@pytest.mark.asyncio
async def test_token_refresh_loop_backs_off_exponentially_on_enomem_and_resets_after_success(
    azure_env: None,
    frozen_clock: time_machine.Coordinates,
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_binary: MagicMock,
) -> None:
    """Proactive refresh failures must back off from TOKEN_REFRESH_MIN_SLEEP_SECONDS up to
    FALLBACK_REFRESH_INTERVAL_SECONDS so transient ENOMEM retries before token expiry."""
    import errno

    expired_url: Final = _db_url_with_token(_entra_jwt(-60))
    monkeypatch.setenv("DATABASE_URL", expired_url)
    wrapper: Final = _azure_wrapper(_entra_jwt(3600))
    wrapper._engine_db_url = expired_url

    attempts = 0
    healthy_replacement: Final = MagicMock(
        connect=AsyncMock(),
        disconnect=AsyncMock(),
        is_connected=MagicMock(return_value=False),
    )

    def _build_prisma() -> MagicMock:
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            return MagicMock(
                connect=AsyncMock(side_effect=OSError(errno.ENOMEM, "Cannot allocate memory")),
                disconnect=AsyncMock(),
                is_connected=MagicMock(return_value=False),
            )
        return healthy_replacement

    mock_prisma_binary.Prisma.side_effect = _build_prisma

    sleeps: Final[list[float]] = []

    async def _record_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) >= 5:
            raise asyncio.CancelledError

    with patch("asyncio.sleep", _record_sleep):
        await wrapper._token_refresh_loop()

    assert sleeps == [
        PrismaWrapper.TOKEN_REFRESH_MIN_SLEEP_SECONDS,
        PrismaWrapper.TOKEN_REFRESH_MIN_SLEEP_SECONDS,
        PrismaWrapper.TOKEN_REFRESH_MIN_SLEEP_SECONDS * 2,
        PrismaWrapper.TOKEN_REFRESH_MIN_SLEEP_SECONDS * 4,
        3600 - PrismaWrapper.TOKEN_REFRESH_BUFFER_SECONDS,
    ]
    assert wrapper._original_prisma is healthy_replacement


@pytest.mark.asyncio
async def test_recreate_prisma_client_mints_fresh_token_when_existing_url_expired(
    azure_env: None,
    frozen_clock: time_machine.Coordinates,
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_binary: MagicMock,
) -> None:
    """Reconnect paths calling recreate_prisma_client(DATABASE_URL) must mint a fresh
    token when the existing URL token is expired instead of spawning an engine with it."""
    expired_url: Final = _db_url_with_token(_entra_jwt(-60))
    monkeypatch.setenv("DATABASE_URL", expired_url)
    fresh_token: Final = _entra_jwt(3600)
    wrapper: Final = _azure_wrapper(fresh_token)
    wrapper._engine_db_url = expired_url

    seen_urls: Final[list[str | None]] = []

    async def _capture_connect() -> None:
        seen_urls.append(os.environ.get("DATABASE_URL"))

    replacement: Final = MagicMock(
        connect=AsyncMock(side_effect=_capture_connect),
        disconnect=AsyncMock(),
        is_connected=MagicMock(return_value=False),
    )
    mock_prisma_binary.Prisma.return_value = replacement

    recreated: Final = await wrapper.recreate_prisma_client(expired_url)

    assert recreated is True
    expected_url: Final = _entra_minted_db_url(fresh_token)
    assert seen_urls == [expected_url]
    assert os.environ["DATABASE_URL"] == expected_url
    assert wrapper._calculate_seconds_until_refresh() == 3600 - PrismaWrapper.TOKEN_REFRESH_BUFFER_SECONDS


@pytest.mark.asyncio
async def test_recreate_prisma_client_restores_url_and_preserves_enomem_when_cleanup_disconnect_fails(
    azure_env: None,
    frozen_clock: time_machine.Coordinates,
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_binary: MagicMock,
) -> None:
    """If spawning the replacement engine fails with ENOMEM and cleanup disconnect() raises,
    the original OSError(ENOMEM) must propagate and DATABASE_URL must be restored."""
    import errno

    expired_url: Final = _db_url_with_token(_entra_jwt(-60))
    monkeypatch.setenv("DATABASE_URL", expired_url)
    wrapper: Final = _azure_wrapper(_entra_jwt(3600))
    wrapper._engine_db_url = expired_url

    replacement: Final = MagicMock(
        connect=AsyncMock(side_effect=OSError(errno.ENOMEM, "Cannot allocate memory")),
        disconnect=AsyncMock(side_effect=RuntimeError("engine process never spawned")),
        is_connected=MagicMock(return_value=False),
    )
    mock_prisma_binary.Prisma.return_value = replacement

    with pytest.raises(OSError, match="Cannot allocate memory") as exc_info:
        await wrapper.recreate_prisma_client(expired_url)

    assert exc_info.value.errno == errno.ENOMEM
    assert os.environ["DATABASE_URL"] == expired_url


@pytest.mark.asyncio
async def test_token_refresh_loop_backs_off_when_token_generation_returns_empty_url(
    azure_env: None,
    frozen_clock: time_machine.Coordinates,
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_binary: MagicMock,
) -> None:
    """When get_rds_iam_token() returns None/empty instead of raising, _safe_refresh_token
    must raise so _token_refresh_loop applies exponential backoff rather than resetting failures."""
    expired_url: Final = _db_url_with_token(_entra_jwt(-60))
    fresh_url: Final = _entra_minted_db_url(_entra_jwt(3600))
    monkeypatch.setenv("DATABASE_URL", expired_url)
    wrapper: Final = _azure_wrapper(_entra_jwt(3600))
    wrapper._engine_db_url = expired_url

    results: Final = iter([None, "", fresh_url])
    monkeypatch.setattr(wrapper, "get_rds_iam_token", lambda: next(results))

    healthy_replacement: Final = MagicMock(
        connect=AsyncMock(),
        disconnect=AsyncMock(),
        is_connected=MagicMock(return_value=False),
    )
    mock_prisma_binary.Prisma.return_value = healthy_replacement

    sleeps: Final[list[float]] = []

    async def _record_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) >= 4:
            raise asyncio.CancelledError

    with patch("asyncio.sleep", _record_sleep):
        await wrapper._token_refresh_loop()

    assert sleeps == [
        PrismaWrapper.TOKEN_REFRESH_MIN_SLEEP_SECONDS,
        PrismaWrapper.TOKEN_REFRESH_MIN_SLEEP_SECONDS,
        PrismaWrapper.TOKEN_REFRESH_MIN_SLEEP_SECONDS * 2,
        3600 - PrismaWrapper.TOKEN_REFRESH_BUFFER_SECONDS,
    ]
    assert wrapper._original_prisma is healthy_replacement
