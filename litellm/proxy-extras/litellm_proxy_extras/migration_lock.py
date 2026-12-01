from __future__ import annotations

import random
import re
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from litellm_proxy_extras._logging import logger
from litellm_proxy_extras._redaction import _redact_credentials
from litellm_proxy_extras.prisma_toolchain import (
    MIGRATION_LOCK_TIMEOUT_ENV_VAR,
    migration_lock_timeout,
)

MIGRATION_LOCK_KEY: Final = int.from_bytes(b"llm_mig2", "big")
PRISMA_ADVISORY_LOCK_KEY: Final = 72707369
PSYCOPG_UNAVAILABLE_HINT: Final = (
    "The litellm[extra_proxy] extra provides psycopg, and PSYCOPG_IMPL=python also needs a system libpq."
)
_SERVER_ANSWERED_MARKERS: Final = ("FATAL:", "SSL", "certificate")


class MigrationConnectionError(RuntimeError):
    pass


class MissingDatabase(MigrationConnectionError):
    def __init__(self, name: str, message: str) -> None:
        super().__init__(message)
        self.name = name


@dataclass(frozen=True)
class AdvisoryLock:
    key: int
    name: str
    holder: str


COORDINATOR_LOCK: Final = AdvisoryLock(
    MIGRATION_LOCK_KEY,
    "v2 migration coordinator lock",
    "another v2 migration resolver",
)
PRISMA_LOCK: Final = AdvisoryLock(
    PRISMA_ADVISORY_LOCK_KEY,
    "Prisma migration lock",
    "another Prisma migration",
)

if TYPE_CHECKING:
    import psycopg


def _migration_url(database_url: str, direct_url: str | None) -> str:
    if not direct_url:
        return database_url
    schema: Final = next((value for key, value in parse_qsl(urlsplit(database_url).query) if key == "schema"), "public")
    direct: Final = urlsplit(direct_url)
    parameters: Final = tuple((key, value) for key, value in parse_qsl(direct.query) if key != "schema")
    return urlunsplit(direct._replace(query=urlencode((*parameters, ("schema", schema)))))


def migration_environment(environment: Mapping[str, str]) -> Mapping[str, str]:
    database_url: Final = environment.get("DATABASE_URL")
    if not database_url:
        return environment
    return {**environment, "DATABASE_URL": _migration_url(database_url, environment.get("DIRECT_URL"))}


@dataclass(frozen=True)
class _LockResult:
    acquired: bool


def _try_lock(connection: psycopg.Connection[tuple[object, ...]], key: int = MIGRATION_LOCK_KEY) -> bool:
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_LockResult)) as cursor:
        row: Final = cursor.execute("SELECT pg_try_advisory_xact_lock(%s) AS acquired", (key,)).fetchone()
    return row is not None and row.acquired


def missing_database(error: psycopg.Error) -> str | None:
    target: Final = error.pgconn.db.decode("utf-8", errors="replace") if error.pgconn else None
    if target and (error.sqlstate == "3D000" or f'database "{target}" does not exist' in str(error)):
        return target
    return None


def _coordination_failure(database_url: str, exc: psycopg.Error, *, connecting: bool) -> str:
    import psycopg

    prefix: Final = "Lost or could not establish v2 migration coordination with the database: "
    raw: Final = str(exc)
    unquoted: Final = re.sub(r"\"[^\"]*\"|'[^']*'", "", raw)
    detail: Final = _redact_credentials(raw).strip()
    if connecting and "password authentication failed" in unquoted.lower():
        return prefix + f"P1000: {detail}"
    if (
        not connecting
        or not isinstance(exc, psycopg.OperationalError)
        or any(marker in unquoted for marker in _SERVER_ANSWERED_MARKERS)
    ):
        return prefix + detail
    parsed_url: Final = urlsplit(database_url)
    try:
        port: Final = parsed_url.port
    except ValueError:
        return prefix + f"P1001: Can't reach database server. {detail}"
    host: Final = parsed_url.hostname or "localhost"
    return prefix + f"P1001: Can't reach database server at `{host}:{port or 5432}`. {detail}"


@dataclass(frozen=True)
class MigrationCoordinator:
    connection: psycopg.Connection[tuple[object, ...]]

    def check_connection(self) -> None:
        self.connection.execute("SELECT 1", prepare=False)

    def release_statement_snapshot(self) -> None:
        # a parameterized statement leaves its portal snapshot registered on the backend until the
        # next statement, and CREATE INDEX CONCURRENTLY waits for every such snapshot to go away
        self.connection.execute("SELECT 1", prepare=False)

    def acquire_prisma_lock(self) -> None:
        deadline: Final = time.monotonic() + migration_lock_timeout()
        while time.monotonic() < deadline:
            if _try_lock(self.connection, PRISMA_ADVISORY_LOCK_KEY):
                return
            time.sleep(min(random.uniform(0.5, 1.5), max(0.0, deadline - time.monotonic())))
        raise RuntimeError(
            "Timed out waiting for Prisma's lock to recover migration history. LiteLLM startup has stopped. "
            "Another migration or a pooled database session may still hold the lock. Check the database lock holder. "
            "When using a transaction pooler, configure DIRECT_URL to reach the same database without the pooler."
        )


@contextmanager
def migration_lock(
    database_url: str,
    lock: AdvisoryLock = COORDINATOR_LOCK,
) -> Generator[MigrationCoordinator, None, None]:
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            f"The {lock.name} needs psycopg, which could not be imported: {exc}. {PSYCOPG_UNAVAILABLE_HINT}"
        ) from exc

    wait_seconds: Final = migration_lock_timeout()
    deadline: Final = time.monotonic() + wait_seconds
    try:
        connection: Final = psycopg.connect(database_url, connect_timeout=10, autocommit=True, client_encoding="utf8")
    except psycopg.Error as exc:
        detail: Final = _coordination_failure(database_url, exc, connecting=True)
        target: Final = missing_database(exc)
        if target is not None:
            raise MissingDatabase(target, detail) from None
        raise MigrationConnectionError(detail) from None
    try:
        with connection:
            coordinator: Final = MigrationCoordinator(connection)
            logger.info("Waiting for the %s (up to %ss)", lock.name, wait_seconds)
            while time.monotonic() < deadline:
                with connection.transaction():
                    connection.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
                    if _try_lock(connection, lock.key):
                        coordinator.check_connection()
                        logger.info("Acquired the %s", lock.name)

                        yield coordinator
                        coordinator.check_connection()
                        return
                time.sleep(min(random.uniform(0.5, 1.5), max(0.0, deadline - time.monotonic())))
    except psycopg.Error as exc:
        raise MigrationConnectionError(_coordination_failure(database_url, exc, connecting=False)) from None
    raise RuntimeError(
        f"Timed out waiting for {lock.holder} after {wait_seconds}s. "
        f"Check the running migration or increase {MIGRATION_LOCK_TIMEOUT_ENV_VAR}."
    )


@contextmanager
def held_migration_lock(connection: psycopg.Connection[tuple[object, ...]]) -> Generator[bool, None, None]:
    """A session-level, non-blocking hold of the migration coordinator lock on an autocommit
    connection, for DDL that cannot run inside a transaction (`CREATE INDEX CONCURRENTLY`).
    Yields whether the lock was acquired; a v2 resolver or another migration job's index build
    holding it yields False. Released on exit."""
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_LockResult)) as cursor:
        row: Final = cursor.execute("SELECT pg_try_advisory_lock(%s) AS acquired", (MIGRATION_LOCK_KEY,)).fetchone()
    acquired: Final = row is not None and row.acquired
    try:
        yield acquired
    finally:
        if acquired:
            connection.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_KEY,))
