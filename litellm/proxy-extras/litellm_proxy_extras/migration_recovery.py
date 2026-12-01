import hashlib
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final
from uuid import uuid4

from litellm_proxy_extras import prisma_toolchain
from litellm_proxy_extras._logging import logger
from litellm_proxy_extras._redaction import _redact_credentials
from litellm_proxy_extras.migration_lock import MigrationCoordinator
from litellm_proxy_extras.sql_migrations import (
    create_ledger,
    ledger_state,
)

if TYPE_CHECKING:
    import psycopg


def migration_files(directory: Path) -> tuple[tuple[str, str], ...]:
    return tuple(
        (path.name, hashlib.sha256((path / "migration.sql").read_bytes()).hexdigest())
        for path in sorted((directory / "migrations").iterdir())
        if path.is_dir()
    )


def has_packaged_history(migrations_dir: Path) -> bool:
    """Whether `migrations_dir` carries exactly the migration files and schema.prisma this package ships,
    the only history the boot baselines an existing database onto."""
    packaged_dir: Final = Path(__file__).parent
    migrations: Final = migration_files(migrations_dir)
    return (
        bool(migrations)
        and migrations == migration_files(packaged_dir)
        and (migrations_dir / "schema.prisma").read_bytes() == (packaged_dir / "schema.prisma").read_bytes()
    )


def baseline_current_schema(
    coordinator: MigrationCoordinator,
    schema: str,
    migrations_dir: Path,
    prisma_command: str,
    prisma_env: Mapping[str, str],
) -> None:
    coordinator.acquire_prisma_lock()
    if ledger_state(coordinator.connection, schema) == "populated":
        return
    if not has_packaged_history(migrations_dir):
        raise RuntimeError("Cannot automatically baseline an existing database with custom migration history.")
    migrations: Final = migration_files(migrations_dir)
    try:
        prisma_toolchain.schema_diff(
            prisma_command,
            (
                "--from-schema-datasource",
                str(migrations_dir / "schema.prisma"),
                "--to-schema-datamodel",
                str(migrations_dir / "schema.prisma"),
                "--exit-code",
            ),
            prisma_env,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            "Cannot automatically baseline this database: its schema has not been verified to match this build. "
            "Establish the existing migration history before retrying. No schema reconciliation was performed. "
            "If using a transaction pooler, configure DIRECT_URL to reach the same database without the pooler. "
            f"Schema verification detail: {_redact_credentials(str(exc.stderr or exc.stdout or type(exc).__name__))}"
        ) from None

    record_baseline(coordinator.connection, schema, migrations)
    logger.warning(
        "Legacy migration history was missing. The existing Prisma schema matches this build; "
        "adopted %s packaged migrations as a baseline. No schema changes were applied, and "
        "historical data backfills were not replayed or verified. Continuing startup; "
        "review any feature-specific backfill requirements.",
        len(migrations),
    )


def record_baseline(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, migrations: tuple[tuple[str, str], ...]
) -> None:
    from psycopg import sql

    ledger: Final = sql.Identifier(schema, "_prisma_migrations")
    if ledger_state(connection, schema) == "missing":
        create_ledger(connection, schema)
    with connection.cursor() as cursor:
        cursor.executemany(
            sql.SQL(
                "INSERT INTO {} (id, checksum, migration_name, logs, started_at, finished_at) "
                "VALUES (%s, %s, %s, '', current_timestamp, current_timestamp)"
            ).format(ledger),
            tuple((str(uuid4()), checksum, name) for name, checksum in migrations),
        )
        if cursor.rowcount != len(migrations):
            raise RuntimeError("Could not record every baseline migration. Inspect the migration history table.")
