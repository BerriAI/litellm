"""PostgreSQL migration diagnostics and the Python interface to the Rust migration engine."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from pydantic import TypeAdapter

from litellm_proxy_extras._redaction import _redact_credentials
from litellm_proxy_extras.migration_lock import MigrationConnectionError, MissingDatabase
from litellm_proxy_extras.migration_policy import matches_migration_checksum, pending_names
from litellm_proxy_extras.prisma_toolchain import MIGRATION_LOCK_TIMEOUT_ENV_VAR, migration_lock_timeout

if TYPE_CHECKING:
    import psycopg

    from litellm.rust_bridge.database import NativeClientIdentity


BASELINE_REQUIRED: Final = (
    "The database has LiteLLM tables but no migration history, and LiteLLM no longer baselines a database on its "
    "own. Confirm the schema matches this release, then record every migration this release ships as applied, "
    "for example with `prisma migrate resolve --applied <name>` for each folder in "
    "litellm_proxy_extras/migrations, and start the proxy again."
)


class ExistingSchema(RuntimeError):
    pass


class InvalidMigrationHistory(RuntimeError):
    pass


class UnfinishedMigration(RuntimeError):
    def __init__(self, name: str, started_at: str, logs: str) -> None:
        super().__init__(f"Migration {name} started at {started_at} has no completion record. {logs}")
        self.name = name
        self.started_at = started_at
        self.logs = logs


class MigrationFailed(RuntimeError):
    def __init__(self, name: str, sqlstate: str | None, detail: str) -> None:
        super().__init__(f"Migration {name} failed ({sqlstate}): {detail}")
        self.name = name
        self.sqlstate = sqlstate
        self.detail = detail


def create_ledger(connection: psycopg.Connection[tuple[object, ...]], schema: str) -> None:
    from psycopg import sql

    connection.execute(
        sql.SQL(
            "CREATE TABLE {} (id varchar(36) PRIMARY KEY NOT NULL, checksum varchar(64) NOT NULL, "
            "finished_at timestamptz, migration_name varchar(255) NOT NULL, logs text, rolled_back_at timestamptz, "
            "started_at timestamptz NOT NULL DEFAULT now(), applied_steps_count integer NOT NULL DEFAULT 0)"
        ).format(sql.Identifier(schema, "_prisma_migrations"))
    )


def ledger_state(
    connection: psycopg.Connection[tuple[object, ...]], schema: str
) -> Literal["missing", "empty", "populated"]:
    from psycopg import sql

    with connection.transaction():
        connection.execute("SET LOCAL row_security = off")
        ledger: Final = sql.Identifier(schema, "_prisma_migrations")
        exists: Final = connection.execute("SELECT to_regclass(%s)", (ledger.as_string(connection),)).fetchone()
        if exists is None or exists[0] is None:
            return "missing"
        row: Final = connection.execute(sql.SQL("SELECT 1 FROM {} LIMIT 1").format(ledger)).fetchone()
        return "populated" if row is not None else "empty"


def _has_user_tables(connection: psycopg.Connection[tuple[object, ...]], schema: str) -> bool:
    tables: Final = connection.execute(
        "SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = %s AND c.relkind IN ('r', 'p') AND c.relname <> '_prisma_migrations' "
        "AND lower(c.relname) NOT IN ('spatial_ref_sys', 'geometry_columns', 'geography_columns', "
        "'raster_columns', 'raster_overviews') LIMIT 1",
        (schema,),
    ).fetchone()
    return tables is not None


def schema_needs_baseline(connection: psycopg.Connection[tuple[object, ...]], schema: str) -> bool:
    return ledger_state(connection, schema) != "populated" and _has_user_tables(connection, schema)


def execute_atomically(connection: psycopg.Connection[tuple[object, ...]], script: str) -> None:
    """Execute SQL under PostgreSQL's prohibition on transaction control inside a function."""
    from psycopg import sql

    body: Final = sql.SQL("BEGIN EXECUTE {}; END").format(sql.Literal(script)).as_string(connection)
    connection.execute(sql.SQL("DO LANGUAGE plpgsql {}").format(sql.Literal(body)))


def pending_scripts(
    connection: psycopg.Connection[tuple[object, ...]], schema: str, migrations_dir: Path, *, has_history: bool
) -> tuple[Path, ...]:
    from psycopg import sql

    query: Final = sql.SQL(
        "SELECT migration_name, checksum FROM {} WHERE finished_at IS NOT NULL AND rolled_back_at IS NULL"
    ).format(sql.Identifier(schema, "_prisma_migrations"))
    applied: Final = connection.execute(query).fetchall() if has_history else ()
    scripts: Final = {p.name: p / "migration.sql" for p in migrations_dir.iterdir() if p.is_dir()}
    for script in scripts.values():
        if not script.is_file():
            raise FileNotFoundError(f"Missing migration SQL file: {script}")
    for name, checksum in applied:
        if (path := scripts.get(str(name))) is not None:
            _verify_finished_script(path, str(checksum))
    return tuple(scripts[name] for name in pending_names(scripts, (str(row[0]) for row in applied)))


def _verify_finished_script(path: Path, checksum: str) -> None:
    source: Final = path.read_bytes()
    if not matches_migration_checksum(path.parent.name, source, checksum):
        raise InvalidMigrationHistory(
            f"Migration {path.parent.name} has an unrecognized checksum. "
            f"History records {checksum}, but {path} has SHA-256 {hashlib.sha256(source).hexdigest()}. "
            "Verify the applied SQL and restore the matching migration file before retrying."
        )


_FAILURE: Final = TypeAdapter(tuple[str, str, str | None, str | None, str | None, str | None, str | None])


@contextmanager
def _migration_errors() -> Iterator[None]:
    from litellm.rust_bridge import _native

    try:
        yield
    except _native.RustMigrationError as exc:
        kind, rendered, migration, sqlstate, started_at, logs, database = _FAILURE.validate_python(exc.args)
        message: Final = _redact_credentials(rendered)
        match kind:
            case "existing_schema":
                raise ExistingSchema(message) from None
            case "unrecognized_checksum":
                raise InvalidMigrationHistory(message) from None
            case "unfinished":
                raise UnfinishedMigration(migration or "", started_at or "", _redact_credentials(logs or "")) from None
            case "migration_failed":
                raise MigrationFailed(migration or "", sqlstate, _redact_credentials(logs or "")) from None
            case "missing_database":
                name: Final = database or ""
                raise MissingDatabase(name, f"Database {name!r} does not exist") from None
            case "connection":
                raise MigrationConnectionError(message) from None
            case "writer_route":
                raise MigrationConnectionError(
                    f"{message}. Set DIRECT_URL to the PostgreSQL writer to run migrations in this schema."
                ) from None
            case "timeout":
                raise TimeoutError(message) from None
            case "lock_timeout":
                raise RuntimeError(
                    f"{message}. Check the running migration or increase {MIGRATION_LOCK_TIMEOUT_ENV_VAR}."
                ) from None
            case _:
                raise RuntimeError(message) from None


def _client_identity(url: str) -> NativeClientIdentity | None:
    from litellm.proxy.db.native_database import client_identity

    return client_identity(url)


def deploy(database_url: str, migrations_dir: Path, timeout: float, *, direct_url: str | None = None) -> int:
    from litellm.rust_bridge import _native

    with _migration_errors():
        return _native.migration_deploy(
            database_url,
            direct_url,
            str(migrations_dir),
            timeout,
            migration_lock_timeout(),
            _client_identity(direct_url or database_url),
        )


def resolve(
    database_url: str,
    migrations_dir: Path,
    name: str,
    *,
    applied: bool,
    expected_started_at: str | None = None,
    direct_url: str | None = None,
) -> None:
    from litellm.rust_bridge import _native

    with _migration_errors():
        _native.migration_resolve(
            database_url,
            direct_url,
            str(migrations_dir),
            name,
            applied,
            expected_started_at,
            migration_lock_timeout(),
            _client_identity(direct_url or database_url),
        )


def recover(
    database_url: str,
    migrations_dir: Path,
    name: str,
    started_at: str | None,
    *,
    direct_url: str | None = None,
) -> bool:
    from litellm.rust_bridge import _native

    with _migration_errors():
        return _native.migration_recover(
            database_url,
            direct_url,
            str(migrations_dir),
            name,
            started_at,
            migration_lock_timeout(),
            _client_identity(direct_url or database_url),
        )
