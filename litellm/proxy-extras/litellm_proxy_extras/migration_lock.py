import importlib
import random
import re
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

from litellm_proxy_extras._logging import logger
from litellm_proxy_extras._redaction import _redact_credentials
from litellm_proxy_extras.prisma_toolchain import (
    MIGRATION_LOCK_TIMEOUT_ENV_VAR,
    migration_lock_timeout,
)

MIGRATION_LOCK_KEY: Final = int.from_bytes(b"llm_mig2", "big")
DB_PUSH_LOCK_KEY: Final = int.from_bytes(b"llm_push", "big")
PRISMA_ADVISORY_LOCK_KEY: Final = 72707369
PRISMA_DISABLE_ADVISORY_LOCK_ENV_VAR: Final = "PRISMA_SCHEMA_DISABLE_ADVISORY_LOCK"
MIGRATION_SESSION_PREFIX: Final = "litellm-migrate-"
PSYCOPG_UNAVAILABLE_HINT: Final = (
    "The litellm[extra_proxy] extra provides psycopg, and PSYCOPG_IMPL=python also needs a system libpq."
)
_SERVER_ANSWERED_MARKERS: Final = ("FATAL:", "SSL", "certificate")


@dataclass(frozen=True, slots=True)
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


def _migration_url(database_url: str, direct_url: "str | None") -> str:
    if not direct_url:
        return database_url
    schema: Final = next((value for key, value in parse_qsl(urlsplit(database_url).query) if key == "schema"), "public")
    direct: Final = urlsplit(direct_url)
    parameters: Final = tuple((key, value) for key, value in parse_qsl(direct.query) if key != "schema")
    return urlunsplit(direct._replace(query=urlencode((*parameters, ("schema", schema)))))


def _psycopg_import_error() -> ImportError | None:
    try:
        importlib.import_module("psycopg")
    except ImportError as exc:
        return exc
    return None


def migration_environment(environment: Mapping[str, str]) -> Mapping[str, str]:
    """Prisma's own advisory lock is disabled only when psycopg loads, because only then can
    `prisma_migration_lock` hold Prisma's key in its place."""
    database_url: Final = environment.get("DATABASE_URL")
    if not database_url:
        return environment
    migration_url: Final = _migration_url(database_url, environment.get("DIRECT_URL"))
    if _psycopg_import_error() is None:
        return {**environment, "DATABASE_URL": migration_url, PRISMA_DISABLE_ADVISORY_LOCK_ENV_VAR: "1"}
    return {
        **{key: value for key, value in environment.items() if key != PRISMA_DISABLE_ADVISORY_LOCK_ENV_VAR},
        "DATABASE_URL": migration_url,
    }


def tagged_environment(environment: Mapping[str, str], application_name: str) -> Mapping[str, str]:
    """Name the Postgres sessions Prisma opens, so the sessions of one killed Prisma command can be found."""
    database_url: Final = environment.get("DATABASE_URL")
    if not database_url:
        return environment
    url: Final = urlsplit(database_url)
    parameters: Final = tuple(
        (key, value) for key, value in parse_qsl(url.query, keep_blank_values=True) if key != "application_name"
    )
    query: Final = urlencode((*parameters, ("application_name", application_name)), quote_via=quote)
    return {**environment, "DATABASE_URL": urlunsplit(url._replace(query=query))}


@dataclass(frozen=True, slots=True)
class _LockResult:
    acquired: bool


def _try_lock(connection: "psycopg.Connection[tuple[object, ...]]", key: int = MIGRATION_LOCK_KEY) -> bool:
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_LockResult)) as cursor:
        row: Final = cursor.execute("SELECT pg_try_advisory_xact_lock(%s) AS acquired", (key,)).fetchone()
    return row is not None and row.acquired


def _coordination_failure(database_url: str, exc: "psycopg.Error", *, connecting: bool) -> str:
    import psycopg

    prefix: Final = "Lost or could not establish v2 migration coordination with the database: "
    raw: Final = str(exc)
    unquoted: Final = re.sub(r"\"[^\"]*\"|'[^']*'", "", raw)
    detail: Final = _redact_credentials(raw).strip()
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


@dataclass(frozen=True, slots=True)
class MigrationCoordinator:
    connection: "psycopg.Connection[tuple[object, ...]]"

    def check_connection(self) -> None:
        self.connection.execute("SELECT 1")

    def release_statement_snapshot(self) -> None:
        # a parameterized statement leaves its portal snapshot registered on the backend until the
        # next statement, and CREATE INDEX CONCURRENTLY waits for every such snapshot to go away
        self.connection.execute("SELECT 1")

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
        raise RuntimeError(_coordination_failure(database_url, exc, connecting=True)) from None
    try:
        with connection:
            coordinator: Final = MigrationCoordinator(connection)
            logger.info("Waiting for the %s (up to %ss)", lock.name, wait_seconds)
            while time.monotonic() < deadline:
                with connection.transaction():
                    if _try_lock(connection, lock.key):
                        logger.info("Acquired the %s", lock.name)

                        yield coordinator
                        coordinator.check_connection()
                        return
                time.sleep(min(random.uniform(0.5, 1.5), max(0.0, deadline - time.monotonic())))
    except psycopg.Error as exc:
        raise RuntimeError(_coordination_failure(database_url, exc, connecting=False)) from None
    raise RuntimeError(
        f"Timed out waiting for {lock.holder} after {wait_seconds}s. "
        f"Check the running migration or increase {MIGRATION_LOCK_TIMEOUT_ENV_VAR}."
    )


@contextmanager
def prisma_migration_lock(database_url: str) -> Generator[None, None, None]:
    """Hold only Prisma's key as an xact lock on a pinned connection with Prisma's session lock disabled.

    This keeps deploy independent of the coordinator key held by request-log index builds. Without
    psycopg, `migration_environment` leaves Prisma's own session lock on and this holds nothing."""
    import_error: Final = _psycopg_import_error()
    if import_error is not None:
        logger.warning(
            "psycopg could not be imported (%s), so prisma runs its migrations under its own advisory lock. %s",
            import_error,
            PSYCOPG_UNAVAILABLE_HINT,
        )
        yield
        return
    with migration_lock(database_url, PRISMA_LOCK) as coordinator:
        coordinator.release_statement_snapshot()
        yield


@contextmanager
def db_push_lock(database_url: str) -> Generator[None, None, None]:
    """Mark a db push as running from its read of which request-log indexes exist until it ends, with a shared
    hold of the db push lock on an autocommit connection, which keeps no snapshot open. An index build that
    started in between would be in the database but not in db push's schema, and db push would drop it with a
    plain DROP INDEX that stalls the table, so `held_migration_lock` refuses every index build step while one
    is marked. db push itself never waits for a build, since a build on a large table, or one a killed pod
    left running in Postgres, would keep the proxy from starting until it ends. Holds nothing without psycopg,
    since no index build runs without it, or when the database cannot be reached, where db push fails anyway."""
    if _psycopg_import_error() is not None:
        yield
        return
    import psycopg

    try:
        connection: Final = psycopg.connect(database_url, connect_timeout=10, autocommit=True, client_encoding="utf8")
    except psycopg.Error as exc:
        logger.warning("Could not mark db push as running, so an index build may start during it: %s", exc)
        yield
        return
    with connection:
        connection.execute("SELECT pg_advisory_lock_shared(%s)", (DB_PUSH_LOCK_KEY,))
        try:
            yield
        finally:
            connection.execute("SELECT pg_advisory_unlock_shared(%s)", (DB_PUSH_LOCK_KEY,))


@contextmanager
def held_migration_lock(connection: "psycopg.Connection[tuple[object, ...]]") -> Generator[bool, None, None]:
    """A session-level, non-blocking hold of the migration coordinator lock on an autocommit
    connection, for DDL that cannot run inside a transaction (`CREATE INDEX CONCURRENTLY`).
    Yields whether the lock was acquired; a v2 resolver or another migration job's index build
    holding it yields False, and so does a db push `db_push_lock` marks as running. Released on exit."""
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_LockResult)) as cursor:
        row: Final = cursor.execute("SELECT pg_try_advisory_lock(%s) AS acquired", (MIGRATION_LOCK_KEY,)).fetchone()
    acquired: Final = row is not None and row.acquired
    try:
        yield acquired and _no_db_push_running(connection)
    finally:
        if acquired:
            connection.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_KEY,))


def _no_db_push_running(connection: "psycopg.Connection[tuple[object, ...]]") -> bool:
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_LockResult)) as cursor:
        row: Final = cursor.execute("SELECT pg_try_advisory_lock(%s) AS acquired", (DB_PUSH_LOCK_KEY,)).fetchone()
    if row is None or not row.acquired:
        logger.info("A db push is running, so this index build step waits for the next index build")
        return False
    connection.execute("SELECT pg_advisory_unlock(%s)", (DB_PUSH_LOCK_KEY,))
    return True
