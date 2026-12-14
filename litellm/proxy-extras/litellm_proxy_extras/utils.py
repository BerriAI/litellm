import glob
import os
import random
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

from litellm_proxy_extras import prisma_toolchain
from litellm_proxy_extras._logging import logger
from litellm_proxy_extras._redaction import _redact_credentials
from litellm_proxy_extras.migration_dry_run import dry_run, resource_version_refusal
from litellm_proxy_extras.migration_dry_run import report as dry_run_report
from litellm_proxy_extras.migration_lock import held_migration_lock
from litellm_proxy_extras.migration_recovery import RESOURCE_VERSION_MIGRATION
from litellm_proxy_extras.prisma_toolchain import (
    PRISMA_COMMAND_TIMEOUT_ENV_VAR,
    PRISMA_MIGRATE_DEPLOY_TIMEOUT_ENV_VAR,
    ensure_prisma_toolchain,
    prisma_command_timeout,
    prisma_migrate_deploy_timeout,
)
from litellm_proxy_extras.replica_identity import (
    REPLICA_IDENTITY_FULL_ENV_VAR,
    apply_replica_identity_full,
)
from litellm_proxy_extras.request_log_indexes import (
    ensure_request_log_indexes,
    filter_request_log_index_diff,
)

if TYPE_CHECKING:
    import psycopg
    import psycopg.sql


class LensCheckConnect(Protocol):
    def __call__(
        self, conninfo: str, *, connect_timeout: int, autocommit: bool, client_encoding: str
    ) -> "psycopg.Connection[tuple[object, ...]]": ...


def str_to_bool(value: str | None) -> bool:
    if value is None:
        return False
    return value.lower() in ("true", "1", "t", "y", "yes")


def _get_prisma_env() -> dict[str, str]:
    """Get environment variables for Prisma, handling offline mode if configured."""
    prisma_env = os.environ.copy()
    if str_to_bool(os.getenv("PRISMA_OFFLINE_MODE")):
        # These env vars prevent Prisma from attempting downloads
        prisma_env["NPM_CONFIG_PREFER_OFFLINE"] = "true"
        prisma_env["NPM_CONFIG_CACHE"] = os.getenv("NPM_CONFIG_CACHE", "/app/.cache/npm")
    return prisma_env


_MIGRATION_TS_RE = re.compile(r"^(\d{14})_")

_MIGRATION_DEADLOCK_MARKER = "deadlock detected"
_MIGRATION_LOCK_TIMEOUT_MARKER = "canceling statement due to lock timeout"
INDEX_REPAIR_ADVISORY_LOCK_KEY: Final = int.from_bytes(b"litellm", "big")
_TRANSIENT_INDEX_SUFFIX_RE: Final = re.compile(r"_cc(?:new|old)\d*$")
_INVALID_LITELLM_INDEXES_SQL: Final = (
    "SELECT n.nspname, c.relname, pg_size_pretty(pg_table_size(t.oid)) "
    "FROM pg_index i "
    "JOIN pg_class c ON c.oid = i.indexrelid "
    "JOIN pg_class t ON t.oid = i.indrelid "
    "JOIN pg_namespace n ON n.oid = t.relnamespace "
    "WHERE NOT i.indisvalid "
    "  AND c.relkind = 'i' "
    "  AND n.nspname = %s "
    "  AND t.relname LIKE %s "
    "  AND NOT EXISTS (SELECT 1 FROM pg_constraint k WHERE k.conindid = i.indexrelid) "
    "ORDER BY c.relname"
)


@dataclass(frozen=True, slots=True)
class _InvalidIndex:
    schema: str
    name: str
    table_size: str


MAX_MIGRATE_DEPLOY_ATTEMPTS = 4
LIBPQ_URL_PARAMS: Final = frozenset(
    {
        "host",
        "sslmode",
        "sslcert",
        "sslkey",
        "sslrootcert",
        "sslpassword",
        "application_name",
        "connect_timeout",
        "client_encoding",
        "options",
        "service",
        "gssencmode",
        "krbsrvname",
        "target_session_attrs",
    }
)


@dataclass(frozen=True)
class _MigrateAttemptBudget:
    """Independent bounds for failed attempts and Prisma lock contention."""

    attempts_left: int
    contention_seconds_left: float = 600.0

    @property
    def exhausted(self) -> bool:
        return self.attempts_left <= 0

    @property
    def attempt_number(self) -> int:
        return MAX_MIGRATE_DEPLOY_ATTEMPTS - self.attempts_left + 1

    def spend(self) -> "_MigrateAttemptBudget":
        return replace(self, attempts_left=self.attempts_left - 1)

    def after_contention(self, elapsed: float) -> "_MigrateAttemptBudget":
        remaining: Final = self.contention_seconds_left - elapsed
        if remaining <= 0:
            raise RuntimeError(
                "Timed out waiting for Prisma's migration advisory lock. Check the running migration "
                "or increase LITELLM_MIGRATION_LOCK_TIMEOUT."
            )
        return replace(self, contention_seconds_left=remaining)


_SPEND_LOGS_ALTER_RE = re.compile(r'^ALTER\s+TABLE\s+"LiteLLM_SpendLogs"\s', re.IGNORECASE)
_SPEND_LOGS_ARTIFACT_DROP_RE = re.compile(r'^DROP\s+TABLE\s+"LiteLLM_SpendLogs_[^"]*"', re.IGNORECASE)
_SPEND_LOGS_PK_CLAUSE_RE = re.compile(
    r'^(?:DROP\s+CONSTRAINT\s+"[^"]*_pkey"'
    r'|ADD\s+(?:CONSTRAINT\s+"[^"]*"\s+)?PRIMARY\s+KEY\s*\([^)]*\))$',
    re.IGNORECASE,
)

PARTITIONED_SPEND_LOGS_PUSH_ERROR = (
    "LiteLLM_SpendLogs is a partitioned table (see litellm/scripts/db/partition_spend_logs.sql), "
    'so its primary key must include the partition key ("startTime"). `prisma db push` '
    "reconciles the database against schema.prisma, which declares the unpartitioned "
    'primary key ("request_id"), and Postgres rejects that rewrite with: unique '
    "constraint on partitioned table must include all partitioning columns. Start the "
    "proxy without --use_prisma_db_push so it uses `prisma migrate deploy`, which only "
    "applies shipped migrations and leaves the partitioned primary key alone."
)


def _without_sql_comments(statement: str) -> str:
    return "\n".join(
        line for line in statement.splitlines() if line.strip() and not line.strip().startswith("--")
    ).strip()


def _without_spend_logs_pk_clauses(statement: str) -> str | None:
    prefix_match = _SPEND_LOGS_ALTER_RE.match(statement)
    if not prefix_match:
        return statement
    kept = tuple(
        clause.strip()
        for clause in statement[prefix_match.end() :].split(",\n")
        if not _SPEND_LOGS_PK_CLAUSE_RE.match(clause.strip())
    )
    if not kept:
        return None
    return statement[: prefix_match.end()] + ",\n".join(kept)


def filter_partitioned_spend_logs_diff(diff_sql: str) -> str:
    """Drop statements from a `prisma migrate diff` script that fight the
    SpendLogs partitioning runbook (litellm/scripts/db/partition_spend_logs.sql): the
    primary-key rewrite on "LiteLLM_SpendLogs", which Postgres rejects on a
    partitioned table, and drops of runbook artifacts such as
    "LiteLLM_SpendLogs_legacy"."""
    kept = tuple(
        filtered
        for statement in diff_sql.split(";")
        for bare in (_without_sql_comments(statement),)
        if bare and not _SPEND_LOGS_ARTIFACT_DROP_RE.match(bare)
        for filtered in (_without_spend_logs_pk_clauses(bare),)
        if filtered is not None
    )
    return "".join(f"{statement};\n\n" for statement in kept)


def _migration_timestamp(name: str) -> int:
    """Extract the leading `YYYYMMDDHHMMSS` timestamp from a migration name.

    Returns 0 if the name doesn't match the Prisma pattern — unexpected-format
    entries sort as "oldest" and are treated as historical.
    """
    m = _MIGRATION_TS_RE.match(name)
    return int(m.group(1)) if m else 0


def _max_migration_timestamp(names) -> int:
    """Max timestamp in a set/list of migration names (0 if empty)."""
    if not names:
        return 0
    return max(_migration_timestamp(n) for n in names)


def _redacted_command(command: object) -> str | tuple[str, ...] | list[str]:
    if isinstance(command, tuple):
        return tuple(_redact_credentials(str(argument)) for argument in command)
    if isinstance(command, list):
        return [_redact_credentials(str(argument)) for argument in command]
    return _redact_credentials(str(command))


def _redact_command_error(error: subprocess.CalledProcessError) -> str:
    redacted_command: Final = _redacted_command(error.cmd)
    return str(subprocess.CalledProcessError(error.returncode, redacted_command))


def _get_prisma_command() -> str:
    """Get the Prisma command to use, bypassing Python wrapper in offline mode."""
    if str_to_bool(os.getenv("PRISMA_OFFLINE_MODE")):
        # Primary location where Prisma Python package installs the CLI
        default_cli_path = "/app/.cache/prisma-python/binaries/node_modules/.bin/prisma"

        # Check if custom path is provided (for flexibility)
        custom_cli_path = os.getenv("PRISMA_CLI_PATH")
        if custom_cli_path and os.path.exists(custom_cli_path):
            logger.info(f"Using custom Prisma CLI at {custom_cli_path}")
            return custom_cli_path

        # Check the default location
        if os.path.exists(default_cli_path):
            logger.info(f"Using cached Prisma CLI at {default_cli_path}")
            return default_cli_path

        # If not found, log warning and fall back
        logger.warning(
            f"Prisma CLI not found at {default_cli_path}. Falling back to Python wrapper (may attempt downloads)"
        )

    # Fall back to the Python wrapper (will work in online mode)
    return "prisma"


def push_schema(prisma_command: str, *, timeout: float, env: Mapping[str, str], skip_generate: bool = False) -> None:
    """Push the schema, then apply the history CHECK constraints Prisma cannot express."""
    ProxyExtrasDBManager.check_resource_version_storage(env, use_migrate=False)
    flags: Final = ("--skip-generate",) if skip_generate else ()
    command: Final = (prisma_command, "db", "push", "--accept-data-loss", *flags)
    prisma_toolchain.run_prisma(command, timeout=timeout, env=env, stdout=None, stderr=None)
    _apply_resource_version_migration(prisma_command, "schema.prisma", timeout, env)


def _apply_resource_version_migration(
    prisma_command: str, schema_path: str, timeout: float, env: Mapping[str, str]
) -> None:
    prisma_toolchain.run_prisma(
        [prisma_command, "db", "execute", "--schema", schema_path, "--file", str(RESOURCE_VERSION_MIGRATION)],
        timeout=timeout,
        env=env,
        stderr=None,
    )


class ProxyExtrasDBManager:
    @staticmethod
    def _get_prisma_dir() -> str:
        """
        Get the path to the migrations directory

        Set os.environ["LITELLM_MIGRATION_DIR"] to a custom migrations directory, to support baselining db in read-only fs.
        """
        custom_migrations_dir = os.getenv("LITELLM_MIGRATION_DIR")
        pkg_migrations_dir = os.path.dirname(__file__)
        if custom_migrations_dir:
            # If migrations_dir exists, copy contents
            if os.path.exists(custom_migrations_dir):
                # Copy contents instead of directory itself
                for item in os.listdir(pkg_migrations_dir):
                    src_path = os.path.join(pkg_migrations_dir, item)
                    dst_path = os.path.join(custom_migrations_dir, item)
                    if os.path.isdir(src_path):
                        shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
                    else:
                        shutil.copy2(src_path, dst_path)
            else:
                # If directory doesn't exist, create it and copy everything
                shutil.copytree(pkg_migrations_dir, custom_migrations_dir)
            return custom_migrations_dir

        return pkg_migrations_dir

    @staticmethod
    def _create_baseline_migration(schema_path: str) -> bool:
        """Create a baseline migration for an existing database"""
        prisma_dir = ProxyExtrasDBManager._get_prisma_dir()
        prisma_dir_path = Path(prisma_dir)
        init_dir = prisma_dir_path / "migrations" / "0_init"

        # Create migrations/0_init directory
        init_dir.mkdir(parents=True, exist_ok=True)

        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            logger.error("DATABASE_URL not set")
            return False
        # Set up environment for offline mode if configured
        prisma_env = _get_prisma_env()

        try:
            # 1. Generate migration SQL file by comparing empty state to current db state
            logger.info("Generating baseline migration...")
            migration_file = init_dir / "migration.sql"
            prisma_toolchain.run_prisma(
                [
                    _get_prisma_command(),
                    "migrate",
                    "diff",
                    "--from-empty",
                    "--to-url",
                    database_url,
                    "--script",
                ],
                stdout=open(migration_file, "w"),
                timeout=prisma_command_timeout(),
                env=prisma_env,
            )

            return True
        except subprocess.TimeoutExpired:
            logger.warning("Migration timed out - the database might be under heavy load.")
            return False
        except subprocess.CalledProcessError as e:
            logger.warning(
                f"Error creating baseline migration: {_redact_command_error(e)}, "
                f"{_redact_credentials(str(e.stderr))}, {_redact_credentials(str(e.stdout))}"
            )
            raise e

    @staticmethod
    def _get_migration_names(migrations_dir: str) -> list[str]:
        """Get all migration directory names from the migrations folder"""
        migration_paths = glob.glob(f"{migrations_dir}/migrations/*/migration.sql")
        logger.info(f"Found {len(migration_paths)} migrations at {migrations_dir}")
        return [Path(p).parent.name for p in migration_paths]

    @staticmethod
    def _roll_back_migration(migration_name: str):
        """Mark a specific migration as rolled back"""
        # Set up environment for offline mode if configured
        prisma_env = _get_prisma_env()
        prisma_toolchain.run_prisma(
            [
                _get_prisma_command(),
                "migrate",
                "resolve",
                "--rolled-back",
                migration_name,
            ],
            timeout=prisma_command_timeout(),
            env=prisma_env,
        )

    @staticmethod
    def _roll_back_migration_best_effort(migration_name: str) -> None:
        """Mark a migration rolled back, tolerating a concurrent resolver
        having already done it."""
        try:
            ProxyExtrasDBManager._roll_back_migration(migration_name)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass

    @staticmethod
    def _read_migration_ledger(query: str, params: tuple[str, ...]) -> "tuple[object, ...] | None":
        database_url: Final = os.getenv("DATABASE_URL")
        if not database_url:
            return None

        try:
            import psycopg
        except ImportError:
            return None

        from psycopg import sql

        cleaned_url: Final = ProxyExtrasDBManager._strip_prisma_query_params(database_url)
        ledger_table: Final = sql.SQL("{}.{}").format(
            sql.Identifier(ProxyExtrasDBManager._prisma_schema_param(database_url) or "public"),
            sql.Identifier("_prisma_migrations"),
        )
        try:
            with psycopg.connect(cleaned_url, connect_timeout=10, autocommit=True, client_encoding="utf8") as conn:
                row: Final = conn.execute(psycopg.sql.SQL(query).format(ledger_table), params).fetchone()
        except (psycopg.OperationalError, psycopg.DatabaseError):
            return None
        return tuple(row) if row is not None else ()

    @staticmethod
    def _failed_migration_logs(migration_name: str, started_at: str) -> str | None:
        row: Final = ProxyExtrasDBManager._read_migration_ledger(
            "SELECT logs FROM {} WHERE migration_name = %s AND started_at = %s::timestamptz "
            "AND finished_at IS NULL AND rolled_back_at IS NULL",
            (migration_name, started_at),
        )
        if row is None:
            return None
        return row[0] if row and isinstance(row[0], str) else ""

    @staticmethod
    def _failed_migration_recovered(migration_name: str, started_at: str) -> bool:
        row: Final = ProxyExtrasDBManager._read_migration_ledger(
            "SELECT 1 FROM {} WHERE migration_name = %s AND started_at = %s::timestamptz "
            "AND (finished_at IS NOT NULL OR rolled_back_at IS NOT NULL)",
            (migration_name, started_at),
        )
        return bool(row)

    @staticmethod
    def _resolve_specific_migration(migration_name: str):
        """Mark a specific migration as applied"""
        prisma_env = _get_prisma_env()
        prisma_toolchain.run_prisma(
            [_get_prisma_command(), "migrate", "resolve", "--applied", migration_name],
            timeout=prisma_command_timeout(),
            env=prisma_env,
        )

    @staticmethod
    def _is_permission_error(error_message: str) -> bool:
        """
        Check if the error message indicates a database permission error.

        Permission errors should NOT be marked as applied, as the migration
        did not actually execute successfully.

        Args:
            error_message: The error message from Prisma migrate

        Returns:
            bool: True if this is a permission error, False otherwise
        """
        permission_patterns = [
            r"Database error code: 42501",  # PostgreSQL insufficient privilege
            r"must be owner of table",
            r"permission denied for schema",
            r"permission denied for table",
            r"must be owner of schema",
        ]

        for pattern in permission_patterns:
            if re.search(pattern, error_message, re.IGNORECASE):
                return True
        return False

    @staticmethod
    def _is_idempotent_error(error_message: str) -> bool:
        """
        Check if the error message indicates an idempotent operation error.

        Idempotent errors (like "column already exists") mean the migration
        has effectively already been applied, so it's safe to mark as applied.

        Args:
            error_message: The error message from Prisma migrate

        Returns:
            bool: True if this is an idempotent error, False otherwise
        """
        idempotent_patterns = [
            r"already exists",
            r"column .* already exists",
            r"duplicate key value violates",
            r"relation .* already exists",
            r"constraint .* already exists",
            r"does not exist",
            r"Can't drop database.* because it doesn't exist",
        ]

        for pattern in idempotent_patterns:
            if re.search(pattern, error_message, re.IGNORECASE):
                return True
        return False

    @staticmethod
    def _filter_migration_job_owned_drift(diff_sql: str, partitioned: bool | None = None) -> str:
        """The drift script without the indexes the migration job builds (the schema
        declares them, the migrations deliberately do not) and, when LiteLLM_SpendLogs
        is partitioned, without its primary-key rewrite and partitioning artifacts."""
        without_indexes: Final = filter_request_log_index_diff(diff_sql)
        is_partitioned: Final = ProxyExtrasDBManager.spend_logs_is_partitioned() if partitioned is None else partitioned
        if not is_partitioned:
            return without_indexes
        logger.info(
            "LiteLLM_SpendLogs is partitioned; removed its primary-key "
            "rewrite and partitioning artifacts from the drift script"
        )
        return filter_partitioned_spend_logs_diff(without_indexes)

    @staticmethod
    def _resolve_all_migrations(migrations_dir: str, schema_path: str, mark_all_applied: bool = True):
        """
        1. Compare the current database state to schema.prisma and generate a migration for the diff.
        2. Run prisma migrate deploy to apply any pending migrations.
        3. Mark all existing migrations as applied.
        """
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            logger.error("DATABASE_URL not set")
            return
        # Prefer DIRECT_URL for schema introspection — pooler URLs (e.g. neon -pooler)
        # do not support the extended query protocol required by prisma migrate diff.
        diff_url = os.getenv("DIRECT_URL") or database_url

        diff_dir = Path(tempfile.mkdtemp(prefix="litellm_migration_diff_"))
        diff_sql_path = diff_dir / "migration.sql"

        # 1. Generate migration SQL for the diff between DB and schema
        try:
            logger.info("Generating migration diff between DB and schema.prisma...")
            with open(diff_sql_path, "w") as f:
                prisma_toolchain.run_prisma(
                    [
                        _get_prisma_command(),
                        "migrate",
                        "diff",
                        "--from-url",
                        diff_url,
                        "--to-schema-datamodel",
                        schema_path,
                        "--script",
                    ],
                    timeout=prisma_command_timeout(),
                    stdout=f,
                    env=_get_prisma_env(),
                )
        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to generate migration diff: {e.stderr}")
        except subprocess.TimeoutExpired:
            logger.warning("Migration diff generation timed out.")

        # check if the migration was created
        if not diff_sql_path.exists():
            logger.warning(
                "Migration diff was not created (prisma migrate diff failed — "
                "likely a pooler URL). Falling back to direct SQL execution of "
                "each migration file."
            )
            # Fall back: run each migration SQL file directly via prisma db execute.
            # This works with pooler URLs (no schema introspection needed) and is
            # safe to re-run because migrations use IF NOT EXISTS / IF EXISTS guards.
            migration_files = sorted(Path(migrations_dir).glob("*/migration.sql"))
            for mig_file in migration_files:
                try:
                    prisma_toolchain.run_prisma(
                        [
                            _get_prisma_command(),
                            "db",
                            "execute",
                            "--file",
                            str(mig_file),
                            "--schema",
                            schema_path,
                        ],
                        timeout=prisma_command_timeout(),
                        env=_get_prisma_env(),
                    )
                    logger.info(f"Applied migration: {mig_file.parent.name}")
                except subprocess.CalledProcessError as e:
                    logger.warning(f"Failed to apply migration {mig_file.parent.name}: {e.stderr}")
                except subprocess.TimeoutExpired:
                    logger.warning(f"Migration {mig_file.parent.name} timed out.")
            return
        logger.info(f"Migration diff created at {diff_sql_path}")

        filtered_sql: Final = ProxyExtrasDBManager._filter_migration_job_owned_drift(diff_sql_path.read_text())
        diff_sql_path.write_text(filtered_sql)
        if not filtered_sql.strip():
            logger.info("Drift script is empty after filtering; nothing to apply")
            if not mark_all_applied:
                return
            ProxyExtrasDBManager._mark_migrations_applied(migrations_dir)
            return

        # 2. Run prisma db execute to apply the migration
        applied_ok = False
        try:
            logger.info("Running prisma db execute to apply the migration diff...")
            result = prisma_toolchain.run_prisma(
                [
                    _get_prisma_command(),
                    "db",
                    "execute",
                    "--file",
                    str(diff_sql_path),
                    "--schema",
                    schema_path,
                ],
                timeout=prisma_command_timeout(),
                env=_get_prisma_env(),
            )
            logger.info(f"prisma db execute stdout: {result.stdout}")
            logger.info("✅ Migration diff applied successfully")
            applied_ok = True
        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to apply migration diff: {e.stderr}")
        except subprocess.TimeoutExpired:
            logger.warning("Migration diff application timed out.")

        # 3. Mark all migrations as applied
        if not mark_all_applied:
            return
        if not applied_ok:
            logger.warning(
                "Drift script failed to apply; NOT marking migrations as "
                "applied so a later migration run can retry them"
            )
            return
        ProxyExtrasDBManager._mark_migrations_applied(migrations_dir)

    @staticmethod
    def _mark_migrations_applied(migrations_dir: str) -> None:
        migration_names: Final = ProxyExtrasDBManager._get_migration_names(migrations_dir)
        if RESOURCE_VERSION_MIGRATION.parent.name in migration_names:
            _apply_resource_version_migration(
                _get_prisma_command(),
                str(Path(migrations_dir) / "schema.prisma"),
                prisma_command_timeout(),
                _get_prisma_env(),
            )
        # Recording 0_init before validation sends a failed retry through historical migrations.
        if "0_init" in migration_names:
            ProxyExtrasDBManager._resolve_specific_migration("0_init")
        remaining: Final = tuple(name for name in migration_names if name != "0_init")
        logger.info(f"Resolving {len(remaining)} migrations")
        for migration_name in remaining:
            try:
                logger.info(f"Resolving migration: {migration_name}")
                prisma_toolchain.run_prisma(
                    [
                        _get_prisma_command(),
                        "migrate",
                        "resolve",
                        "--applied",
                        migration_name,
                    ],
                    timeout=prisma_command_timeout(),
                    env=_get_prisma_env(),
                )
                logger.debug(f"Resolved migration: {migration_name}")
            except subprocess.CalledProcessError as e:
                if "is already recorded as applied in the database." not in e.stderr:
                    logger.warning(f"Failed to resolve migration {migration_name}: {e.stderr}")

    @staticmethod
    def _legacy_schema_object_exists(query: str, subject: str, connect: LensCheckConnect | None) -> bool:
        database_url: Final = os.environ.get("DATABASE_URL")
        if not database_url:
            return False
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(f"Install psycopg to verify {subject} data safety before prisma db push.") from exc
        open_connection: Final = connect if connect is not None else psycopg.connect
        try:
            with open_connection(
                ProxyExtrasDBManager._strip_prisma_query_params(database_url),
                connect_timeout=10,
                autocommit=True,
                client_encoding="utf8",
            ) as connection:
                return (
                    connection.execute(
                        query, (ProxyExtrasDBManager._prisma_schema_param(database_url) or "public",)
                    ).fetchone()
                    is not None
                )
        except psycopg.Error as exc:
            raise RuntimeError(
                f"Cannot verify {subject} data safety; refusing prisma db push. "
                f"The database check failed: {_redact_credentials(str(exc)).strip()}"
            ) from exc

    @staticmethod
    def raise_if_lens_rename_pending(connect: LensCheckConnect | None = None) -> None:
        if ProxyExtrasDBManager._legacy_schema_object_exists(
            "SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname=%s AND c.relname IN ('LiteLLM_Engine', 'LiteLLM_EngineRun', 'LiteLLM_EngineWorker') "
            "LIMIT 1",
            "Lens",
            connect,
        ):
            raise RuntimeError(
                "Legacy Lens tables exist. prisma db push would drop saved Lens data. "
                "Apply the shipped 20261001100000_rename_lens migration to this database schema before retrying. "
                "Deployments using migration history can upgrade without --use_prisma_db_push instead."
            )

    @staticmethod
    def raise_if_customer_member_budget_rename_pending(connect: LensCheckConnect | None = None) -> None:
        if ProxyExtrasDBManager._legacy_schema_object_exists(
            "SELECT 1 FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid "
            "JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname=%s AND c.relname='LiteLLM_CustomerMemberTable' "
            "AND a.attname='budget_template_id' AND NOT a.attisdropped LIMIT 1",
            "customer member budget",
            connect,
        ):
            raise RuntimeError(
                "LiteLLM_CustomerMemberTable still has the budget_template_id column. Syncing the schema would drop it "
                "and treat every customer member budget override as the member's budget. Apply the shipped "
                "20261112120000_rename_customer_member_budget_columns migration to this database schema "
                "before retrying. Deployments with migration history upgrade without this step."
            )

    @staticmethod
    def spend_logs_is_partitioned() -> bool:
        """True when the connected database's LiteLLM_SpendLogs is a
        partitioned table in Prisma's target schema (the `schema` URL param,
        falling back to Prisma's default target, public), i.e. the operator
        ran litellm/scripts/db/partition_spend_logs.sql. Returns False when psycopg is
        unavailable or the database cannot be reached, preserving the
        pre-existing behavior in those cases."""
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            return False

        try:
            import psycopg
        except ImportError:
            logger.warning(
                "psycopg is not installed; skipping the LiteLLM_SpendLogs "
                "partition check. If this table is partitioned (see "
                "litellm/scripts/db/partition_spend_logs.sql), schema reconciliation "
                "will try to rewrite its primary key and fail. Install the "
                "litellm[extra_proxy] extra, which now includes psycopg."
            )
            return False

        cleaned_url = ProxyExtrasDBManager._strip_prisma_query_params(database_url)
        try:
            with psycopg.connect(cleaned_url, connect_timeout=10, autocommit=True, client_encoding="utf8") as conn:
                row = conn.execute(
                    "SELECT 1 "
                    "FROM pg_partitioned_table pt "
                    "JOIN pg_class c ON c.oid = pt.partrelid "
                    "JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE c.relname = 'LiteLLM_SpendLogs' "
                    "  AND n.nspname = %s",
                    (ProxyExtrasDBManager._prisma_schema_param(database_url) or "public",),
                ).fetchone()
        except (psycopg.OperationalError, psycopg.DatabaseError):
            return False
        return row is not None

    @staticmethod
    def _prisma_schema_param(url: str) -> str | None:
        """The `schema` query param Prisma uses to pick its target schema,
        or None when the URL does not set one."""
        from urllib.parse import parse_qsl, urlparse

        return next(
            (v for k, v in parse_qsl(urlparse(url).query) if k == "schema"),
            None,
        )

    @staticmethod
    def _strip_prisma_query_params(url: str) -> str:
        """Rewrite a Prisma-dialect URL for libpq: drop the Prisma-only params
        (connection_limit, pool_timeout, schema, pgbouncer, sslaccept, ...) and
        translate Prisma's TLS params back, since libpq reads ``sslcert`` as a
        client certificate where Prisma reads it as the CA."""
        from urllib.parse import parse_qsl, quote, unquote, urlencode, urlparse, urlunparse

        parsed: Final = urlparse(url)
        netloc: Final = parsed.netloc
        userinfo, separator, hostport = netloc.rpartition("@")
        user, password_separator, password = userinfo.partition(":")
        canonical_userinfo: Final = quote(unquote(user), safe="") + (
            password_separator + quote(unquote(password), safe="") if password_separator else ""
        )
        canonical_netloc: Final = f"{canonical_userinfo}{separator}{hostport}" if separator else netloc
        if not parsed.query:
            return url if canonical_netloc == netloc else urlunparse(parsed._replace(netloc=canonical_netloc))
        pairs: Final = tuple(parse_qsl(parsed.query))
        kept: Final = tuple((k, v) for k, v in pairs if k in LIBPQ_URL_PARAMS)
        sslaccept: Final = next((v for k, v in pairs if k == "sslaccept"), None)
        libpq_pairs: Final = ProxyExtrasDBManager._libpq_tls_params(kept, sslaccept)
        return urlunparse(parsed._replace(netloc=canonical_netloc, query=urlencode(libpq_pairs, quote_via=quote)))

    @staticmethod
    def _libpq_tls_params(
        pairs: "tuple[tuple[str, str], ...]", sslaccept: "str | None"
    ) -> "tuple[tuple[str, str], ...]":
        """Undo ``translate_libpq_ssl_params``. Prisma's ``sslcert`` is the CA and
        ``sslaccept=strict`` checks chain and hostname, which libpq only does in
        ``sslmode=verify-full``, so strict becomes ``sslrootcert`` plus
        ``verify-full`` whatever ``sslmode`` said (``disable`` stays off). Prisma
        defaults an absent ``sslaccept`` to ``accept_invalid_certs`` and anything
        else to strict. Without strict it checks nothing, so the CA is dropped and
        ``sslmode`` is kept as is: libpq only verifies when a root cert is present.
        A URL that also carries ``sslkey`` is libpq's own client-certificate form
        and is kept."""
        keys: Final = frozenset(k for k, _ in pairs)
        if "sslcert" not in keys or "sslkey" in keys:
            return pairs
        sslmode: Final = next((v for k, v in pairs if k == "sslmode"), None)
        rest: Final = tuple((k, v) for k, v in pairs if k not in ("sslcert", "sslmode"))
        if sslaccept in (None, "accept_invalid_certs") or sslmode == "disable":
            return rest if sslmode is None else rest + (("sslmode", sslmode),)
        root_cert: Final = tuple(("sslrootcert", v) for k, v in pairs if k == "sslcert" and "sslrootcert" not in keys)
        return rest + root_cert + (("sslmode", "verify-full"),)

    @staticmethod
    def _warn_if_db_ahead_of_head(migrations_dir: str) -> None:
        """
        Log a warning if _prisma_migrations contains applied migrations with
        timestamps newer than every migration this build ships.

        This is informational only for the v2 resolver — it tells the operator
        the DB was likely migrated by a newer deployment, which is usually a
        signal that this (older) version shouldn't run against it. We do NOT
        block startup: many users have weird _prisma_migrations state from
        prior thrashing bugs, and blocking them would be a breaking change.

        Safe no-op if psycopg isn't installed or DB isn't reachable.
        """
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            return

        try:
            import psycopg
        except ImportError:
            return

        cleaned_url = ProxyExtrasDBManager._strip_prisma_query_params(database_url)
        known = set(ProxyExtrasDBManager._get_migration_names(migrations_dir))

        try:
            # autocommit=True keeps the SELECT outside a transaction. Without
            # it, psycopg3's `with conn` calls COMMIT on clean exit — which
            # fails after `UndefinedTable` (fresh DB) leaves the transaction
            # in an aborted state.
            with psycopg.connect(cleaned_url, connect_timeout=10, autocommit=True, client_encoding="utf8") as conn:
                try:
                    rows = conn.execute(
                        "SELECT migration_name FROM _prisma_migrations "
                        "WHERE finished_at IS NOT NULL AND rolled_back_at IS NULL"
                    ).fetchall()
                except psycopg.errors.UndefinedTable:
                    return
        except (psycopg.OperationalError, psycopg.DatabaseError):
            # Swallow connection failures AND any other DB-layer error
            # (e.g. InsufficientPrivilege if the runtime user lacks SELECT
            # on _prisma_migrations). This is an informational check —
            # never block startup on it.
            return

        applied = {r[0] for r in rows}
        unknown = applied - known
        if not unknown:
            return

        head_newest_ts = _max_migration_timestamp(known)
        hostile = {name for name in unknown if _migration_timestamp(name) > head_newest_ts}
        if not hostile:
            return

        sorted_hostile = sorted(hostile)
        logger.warning(
            "Database has %d migration(s) applied that are NEWER than any "
            "migration this LiteLLM version ships. This usually means the "
            "database was migrated by a newer LiteLLM deployment. Some API "
            "endpoints may fail because this proxy's Prisma client does not "
            "know about those schema changes. Consider upgrading this "
            "deployment. Unknown: %s",
            len(hostile),
            ", ".join(sorted_hostile[:5]) + (" ..." if len(sorted_hostile) > 5 else ""),
        )

    @staticmethod
    def _invalid_litellm_indexes(
        conn: "psycopg.Connection[tuple[str, str, str]]", schema: str
    ) -> tuple[_InvalidIndex, ...]:
        rows: Final = conn.execute(_INVALID_LITELLM_INDEXES_SQL, (schema, "LiteLLM\\_%")).fetchall()
        return tuple(_InvalidIndex(*row) for row in rows)

    @staticmethod
    def _index_repair(index: _InvalidIndex) -> tuple["psycopg.sql.Composed", str]:
        from psycopg import sql

        target: Final = sql.Identifier(index.schema, index.name)
        if _TRANSIENT_INDEX_SUFFIX_RE.search(index.name):
            return sql.SQL("DROP INDEX CONCURRENTLY IF EXISTS {}").format(target), "Dropped leftover"
        return sql.SQL("REINDEX INDEX CONCURRENTLY {}").format(target), "Rebuilt"

    @staticmethod
    def _repair_index(conn: "psycopg.Connection[tuple[str, str, str]]", index: _InvalidIndex) -> None:
        import psycopg

        statement, action = ProxyExtrasDBManager._index_repair(index)
        try:
            conn.execute(statement)
        except psycopg.Error as e:
            logger.warning(
                "Could not repair invalid index %s.%s, will retry on the next database setup run. "
                "If this keeps happening, run `%s` by hand as the index owner. Error: %s",
                index.schema,
                index.name,
                statement.as_string(conn),
                e,
            )
            return
        logger.info("%s invalid index %s.%s", action, index.schema, index.name)

    @staticmethod
    def repair_invalid_indexes(
        lock_timeout: str = "30s",
        repair: "Callable[[psycopg.Connection[tuple[str, str, str]], _InvalidIndex], None] | None" = None,
    ) -> bool:
        """Rebuild LiteLLM indexes an interrupted CREATE INDEX CONCURRENTLY left
        INVALID (a migration deadlock between replicas is the usual cause; the
        retried migration skips them because of IF NOT EXISTS). Never raises:
        returns True when no invalid index remains, False when the repair was
        skipped or failed and will be retried on the next database setup run. Looks in the
        schema DATABASE_URL names, the only URL Prisma migrates through, but
        connects over DIRECT_URL when set: the session settings, the advisory
        lock and REINDEX CONCURRENTLY all need one server session, which a
        transaction pooler does not give. Each rebuild holds the migration
        coordinator lock on its own, like the migration job's index build, so a resolver
        booting on another replica waits for one index at most."""
        prisma_url: Final = os.getenv("DATABASE_URL")
        if not prisma_url:
            return False

        try:
            import psycopg
            from psycopg import sql
        except ImportError:
            logger.warning(
                "psycopg is not installed; skipping the invalid index check. "
                "Install the litellm[extra_proxy] extra, which includes psycopg."
            )
            return False

        schema: Final = ProxyExtrasDBManager._prisma_schema_param(prisma_url) or "public"
        cleaned_url: Final = ProxyExtrasDBManager._strip_prisma_query_params(os.getenv("DIRECT_URL") or prisma_url)
        try:
            with (
                psycopg.connect(cleaned_url, connect_timeout=10, autocommit=True, client_encoding="utf8") as conn,
                ExitStack() as stack,
            ):
                with conn.transaction():
                    conn.execute("SET LOCAL statement_timeout = 0")
                    conn.execute(sql.SQL("SET LOCAL lock_timeout = {}").format(sql.Literal(lock_timeout)))
                    found: Final = ProxyExtrasDBManager._invalid_litellm_indexes(conn, schema)
                if not found:
                    return True
                stack.callback(ProxyExtrasDBManager._reset_session_timeouts, conn)
                conn.execute("SET statement_timeout = 0")
                conn.execute(sql.SQL("SET lock_timeout = {}").format(sql.Literal(lock_timeout)))
                logger.warning(
                    "Found %d invalid index(es) left by an interrupted CREATE INDEX CONCURRENTLY, rebuilding: %s",
                    len(found),
                    ", ".join(f"{index.name} (table size {index.table_size})" for index in found),
                )
                lock_row: Final = conn.execute(
                    "SELECT pg_try_advisory_lock(%s)", (INDEX_REPAIR_ADVISORY_LOCK_KEY,)
                ).fetchone()
                if lock_row is None or not lock_row[0]:
                    logger.info("Another replica is already rebuilding the invalid indexes, skipping")
                    return False
                stack.callback(ProxyExtrasDBManager._release_index_repair_lock, conn)
                repair_one: Final = repair or ProxyExtrasDBManager._repair_index
                repaired: Final = all(
                    ProxyExtrasDBManager._repair_under_migration_lock(conn, schema, index, repair_one)
                    for index in found
                )
                if not repaired:
                    return False
                remaining: Final = ProxyExtrasDBManager._invalid_litellm_indexes(conn, schema)
        except psycopg.Error as e:
            logger.warning(
                "Could not check for invalid indexes, will retry on the next database setup run. Error: %s", e
            )
            return False
        return not remaining

    @staticmethod
    def _reset_session_timeouts(conn: "psycopg.Connection[tuple[str, str, str]]") -> None:
        import psycopg

        try:
            conn.execute("RESET statement_timeout; RESET lock_timeout")
        except psycopg.Error as e:
            logger.warning(
                "Could not reset the session timeouts the invalid index repair set. Behind a transaction "
                "pooler they stay on the pooled server connection until it is recycled. Error: %s",
                e,
            )

    @staticmethod
    def _release_index_repair_lock(conn: "psycopg.Connection[tuple[str, str, str]]") -> None:
        import psycopg

        try:
            conn.execute("SELECT pg_advisory_unlock(%s)", (INDEX_REPAIR_ADVISORY_LOCK_KEY,))
        except psycopg.Error as e:
            logger.warning(
                "Could not release the invalid index repair lock. Behind a transaction pooler it stays on "
                "the pooled server connection until it is recycled, and the repair is skipped while another "
                "client uses that connection. Error: %s",
                e,
            )

    @staticmethod
    def _repair_under_migration_lock(
        conn: "psycopg.Connection[tuple[str, str, str]]",
        schema: str,
        index: _InvalidIndex,
        repair: "Callable[[psycopg.Connection[tuple[str, str, str]], _InvalidIndex], None]",
    ) -> bool:
        """Rebuild one index under the migration coordinator lock, skipping it when a
        migration job finished or dropped it in the meantime. False when another process
        holds the lock, so the check waits for the next database setup run."""
        with held_migration_lock(conn) as held:
            if not held:
                logger.info(
                    "Another process is building indexes under the migration lock, leaving the "
                    "invalid index check to the next database setup run"
                )
                return False
            still_invalid: Final = ProxyExtrasDBManager._invalid_litellm_indexes(conn, schema)
            if any(found.schema == index.schema and found.name == index.name for found in still_invalid):
                repair(conn, index)
            return True

    @staticmethod
    def _setup_database_v2(use_migrate: bool) -> bool:
        if not use_migrate:
            return ProxyExtrasDBManager._run_database_v2(False)
        from litellm_proxy_extras.migration_lock import (
            migration_environment,
            migration_lock,
            prisma_migration_lock,
        )
        from litellm_proxy_extras.migration_recovery import (
            baseline_current_schema,
            recover_completed_migration,
            roll_back_killed_migration,
            roll_back_replayable_failed_migration,
        )

        database_url: Final = os.environ.get("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is required for v2 migrations")
        lock_url: Final = ProxyExtrasDBManager._strip_prisma_query_params(os.environ.get("DIRECT_URL") or database_url)
        schema: Final = ProxyExtrasDBManager._prisma_schema_param(database_url) or "public"

        def recover_completed(name: str) -> bool:
            if Path(name).name != name or "\\" in name:
                return False
            migration: Final = Path(os.getcwd()) / "migrations" / name / "migration.sql"
            if not migration.is_file():
                return False
            with migration_lock(lock_url) as coordinator:
                return recover_completed_migration(
                    coordinator, schema, migration
                ) or roll_back_replayable_failed_migration(coordinator, schema, migration)

        def baseline_existing(migrations_dir: str) -> None:
            with migration_lock(lock_url) as coordinator:
                baseline_current_schema(
                    coordinator,
                    schema,
                    Path(migrations_dir),
                    _get_prisma_command(),
                    migration_environment(_get_prisma_env()),
                )

        def roll_back_killed(session_name: str, attempt_started: float) -> None:
            roll_back_killed_migration(lock_url, schema, session_name, attempt_started)

        while not ProxyExtrasDBManager._run_database_v2(
            True, recover_completed, baseline_existing, lambda: prisma_migration_lock(lock_url), roll_back_killed
        ):
            continue
        return True

    @staticmethod
    def _run_database_v2(
        use_migrate: bool,
        recover_completed: Callable[[str], bool] = lambda name: False,
        baseline_existing: "Callable[[str], None] | None" = None,
        deploy_lock: Callable[[], AbstractContextManager[None]] = nullcontext,
        roll_back_killed: Callable[[str, float], None] = lambda session_name, attempt_started: None,
    ) -> bool:
        """
        v2 migration resolver (opt-in via --use_v2_migration_resolver).

        Runs `prisma migrate deploy`, baselines verified existing schemas,
        and recovers confirmed SQL completion or reported deadlocks. It does
        NOT call `_resolve_all_migrations` — the diff-and-force recovery that
        caused schema thrashing when two LiteLLM versions contended for the
        same DB during rolling deploys.

        Ahead-of-HEAD state (DB has migrations newer than this build ships)
        is logged as a warning, not a fatal error — users whose DBs got into
        weird shapes from the old thrashing should still be able to start.

        False requests a committed recovery checkpoint and another deploy
        pass. True means every pending migration is complete.
        """
        migrations_dir = ProxyExtrasDBManager._get_prisma_dir()

        if not use_migrate:
            ProxyExtrasDBManager.raise_if_lens_rename_pending()
            ProxyExtrasDBManager.raise_if_customer_member_budget_rename_pending()
            if ProxyExtrasDBManager.spend_logs_is_partitioned():
                raise RuntimeError(PARTITIONED_SPEND_LOGS_PUSH_ERROR)
            original_dir = os.getcwd()
            os.chdir(migrations_dir)
            try:
                push_schema(_get_prisma_command(), timeout=prisma_command_timeout(), env=_get_prisma_env())
                return True
            except (
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
            ) as e:
                # Re-raise as RuntimeError so proxy_cli.py's
                # `except RuntimeError` catches it and exits cleanly.
                raise RuntimeError(f"prisma db push failed.\n\nDetail: {e}") from e
            finally:
                os.chdir(original_dir)

        # Informational — never blocks.
        ProxyExtrasDBManager._warn_if_db_ahead_of_head(migrations_dir)

        original_dir = os.getcwd()
        os.chdir(migrations_dir)
        deploy_timeout = prisma_migrate_deploy_timeout()
        from litellm_proxy_extras.migration_lock import migration_environment, migration_lock_timeout

        migration_env: Final = migration_environment(_get_prisma_env())

        budget = _MigrateAttemptBudget(
            attempts_left=MAX_MIGRATE_DEPLOY_ATTEMPTS,
            contention_seconds_left=migration_lock_timeout(),
        )
        try:
            while not budget.exhausted:
                attempt_started = time.monotonic()
                try:
                    result = ProxyExtrasDBManager._migrate_deploy_under_lock(
                        migration_env, deploy_timeout, deploy_lock, roll_back_killed
                    )
                    logger.info(f"prisma migrate deploy stdout: {result.stdout}")
                    return True

                except subprocess.TimeoutExpired:
                    logger.warning(
                        "prisma migrate deploy attempt %s timed out after %ss, retrying. "
                        "Raise %s if this database needs longer to apply its pending migrations.",
                        budget.attempt_number,
                        deploy_timeout,
                        PRISMA_MIGRATE_DEPLOY_TIMEOUT_ENV_VAR,
                    )
                    next_budget = budget.spend()

                except subprocess.CalledProcessError as e:
                    if "P3005" in (e.stderr or "") and baseline_existing is not None:
                        baseline_existing(migrations_dir)
                        return False
                    failed_migration = ProxyExtrasDBManager._v2_failed_migration_name(e.stderr or "")
                    if failed_migration and recover_completed(failed_migration):
                        return False
                    next_budget = ProxyExtrasDBManager._budget_after_deploy_failure(
                        e,
                        budget,
                        time.monotonic() - attempt_started,
                        deploy_lock=deploy_lock,
                    )

                if next_budget.attempts_left < budget.attempts_left:
                    time.sleep(random.randrange(5, 15))
                budget = next_budget  # rebind-ok: the loop carries the budget from one migrate deploy pass to the next

            raise RuntimeError(
                f"Database migration failed after {MAX_MIGRATE_DEPLOY_ATTEMPTS} "
                "attempts that made no progress (timeouts, lock timeouts or deadlock retries). "
                "Check database connectivity, load and _prisma_migrations ledger state. "
                "If a migration hit SET LOCAL lock_timeout, check for long-running transactions on the migrated tables. "
                f"Raise {PRISMA_MIGRATE_DEPLOY_TIMEOUT_ENV_VAR} if the attempts timed out."
            )
        finally:
            os.chdir(original_dir)

    @staticmethod
    def _migrate_deploy_under_lock(
        migration_env: Mapping[str, str],
        deploy_timeout: float,
        deploy_lock: Callable[[], AbstractContextManager[None]],
        roll_back_killed: Callable[[str, float], None],
    ) -> "subprocess.CompletedProcess[str]":
        from litellm_proxy_extras.migration_lock import tagged_environment

        session_name: Final = f"litellm-migrate-{secrets.token_hex(8)}"
        started: Final = time.monotonic()
        with deploy_lock():
            try:
                return prisma_toolchain.run_prisma(
                    [_get_prisma_command(), "migrate", "deploy"],
                    timeout=deploy_timeout,
                    env=tagged_environment(migration_env, session_name),
                )
            except subprocess.TimeoutExpired:
                roll_back_killed(session_name, started)
                raise

    @staticmethod
    def _v2_failed_migration_name(stderr: str) -> "str | None":
        if "P3009" in stderr:
            match = re.search(r"`(\d+_[^`\r\n]+)`", stderr)
            return match.group(1) if match else None
        if "P3018" in stderr:
            match = re.search(r"Migration name: (\d+_[^\r\n]+)", stderr)
            return match.group(1) if match else None
        return None

    @staticmethod
    def _v2_failed_migration_started_at(stderr: str, migration_name: str) -> "str | None":
        match: Final = re.search(rf"`{re.escape(migration_name)}` migration started at ([^\r\n]+?) failed", stderr)
        return match.group(1) if match else None

    @staticmethod
    def _v2_roll_back_migration_best_effort(
        migration_name: str,
        deploy_lock: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> None:
        from litellm_proxy_extras.migration_lock import migration_environment

        try:
            with deploy_lock():
                prisma_toolchain.run_prisma(
                    [_get_prisma_command(), "migrate", "resolve", "--rolled-back", migration_name],
                    timeout=prisma_command_timeout(),
                    env=migration_environment(_get_prisma_env()),
                )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass

    @staticmethod
    def _budget_after_deploy_failure(
        error: subprocess.CalledProcessError,
        budget: "_MigrateAttemptBudget",
        attempt_seconds: float = 0.0,
        deploy_lock: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> "_MigrateAttemptBudget":
        """Recover from one failed `prisma migrate deploy`, and price the pass.

        Returns the budget the next pass runs under, or raises when the failure
        is not one this resolver knows how to recover from.
        """
        stderr = error.stderr or ""

        if "P3009" in stderr:
            migration_name = ProxyExtrasDBManager._v2_failed_migration_name(stderr)
            started_at: Final = (
                ProxyExtrasDBManager._v2_failed_migration_started_at(stderr, migration_name) if migration_name else None
            )
            if migration_name and started_at:
                ledger_logs: Final = ProxyExtrasDBManager._failed_migration_logs(migration_name, started_at)
                if ledger_logs and _MIGRATION_DEADLOCK_MARKER in ledger_logs:
                    logger.info(
                        "Migration %s failed in a concurrent migrate deploy "
                        "deadlock race, rolling its ledger row back and retrying",
                        migration_name,
                    )
                    ProxyExtrasDBManager._v2_roll_back_migration_best_effort(migration_name, deploy_lock)
                    return budget.spend()
                if ledger_logs and _MIGRATION_LOCK_TIMEOUT_MARKER in ledger_logs:
                    logger.info(
                        "Migration %s timed out waiting for a table lock, rolling its ledger row back and retrying",
                        migration_name,
                    )
                    ProxyExtrasDBManager._v2_roll_back_migration_best_effort(migration_name, deploy_lock)
                    return budget.spend()
                if ProxyExtrasDBManager._failed_migration_recovered(migration_name, started_at):
                    logger.info(
                        "Migration %s started at %s was already rolled back or completed by a concurrent "
                        "migrate deploy, retrying",
                        migration_name,
                        started_at,
                    )
                    return budget.spend()
            raise RuntimeError(
                "Migration completion could not be verified. LiteLLM startup has stopped.\n\n"
                f"Prisma migration history (migration name and start time):\n{stderr}\n\n"
                "A migration has a start record but no successful completion record. "
                "LiteLLM cannot determine whether its SQL committed from this record alone. "
                "Startup stopped to avoid repeating or skipping database changes.\n\n"
                "Before resolving, stop other migration runners and inspect _prisma_migrations, "
                "the named migration.sql from this build, database logs, and the actual database objects and data. "
                "Use the same database and this build's schema and migration files for recovery:\n"
                "- Only after verifying every migration change is present, run "
                "prisma migrate resolve --applied <migration_name>, then retry startup.\n"
                "- Only after verifying no migration changes remain (or fully undoing partial changes), run "
                "prisma migrate resolve --rolled-back <migration_name>, then retry startup. "
                "This command updates history; it does not undo SQL.\n"
                "Replace <migration_name> with the reported name. If the outcome remains uncertain, "
                "leave migration history unchanged and contact your database administrator. "
                "Repeated restarts alone will not resolve this state."
            ) from error

        if "P3018" in stderr:
            if ProxyExtrasDBManager._is_permission_error(stderr):
                raise RuntimeError(
                    "Database migration failed due to insufficient "
                    "permissions. Please grant the required privileges "
                    f"and retry.\n\nPrisma error:\n{stderr}"
                ) from error

            migration_name = ProxyExtrasDBManager._v2_failed_migration_name(stderr)
            if migration_name and _MIGRATION_DEADLOCK_MARKER in stderr:
                logger.info(
                    "Migration %s deadlocked against a concurrent migrate deploy, "
                    "rolling its ledger row back and retrying",
                    migration_name,
                )
                ProxyExtrasDBManager._v2_roll_back_migration_best_effort(migration_name, deploy_lock)
                return budget.spend()

            if migration_name and _MIGRATION_LOCK_TIMEOUT_MARKER in stderr:
                ProxyExtrasDBManager._log_migration_lock_holders(migration_name)
                logger.warning(
                    "Migration %s timed out waiting for a table lock after hitting SET LOCAL lock_timeout, rolling "
                    "its ledger row back and retrying. Check for long-running transactions on the migrated tables.",
                    migration_name,
                )
                ProxyExtrasDBManager._v2_roll_back_migration_best_effort(migration_name, deploy_lock)
                return budget.spend()

            raise RuntimeError(
                "Database migration failed and cannot be auto-recovered. "
                f"Manual intervention required.\n\nPrisma error:\n{stderr}"
            ) from error

        if _MIGRATION_DEADLOCK_MARKER in stderr:
            logger.info(
                "prisma migrate deploy attempt %s deadlocked against a concurrent migrate deploy, retrying",
                budget.attempt_number,
            )
            return budget.spend()

        if _MIGRATION_LOCK_TIMEOUT_MARKER in stderr:
            logger.info(
                "Waiting for the advisory lock held by another Prisma migration; "
                "contention does not spend a migration failure attempt"
            )
            return budget.after_contention(attempt_seconds)

        if "P1002" in stderr and "advisory lock" in stderr:
            logger.info(
                "Waiting for the advisory lock held by another Prisma migration; "
                "contention does not spend a migration failure attempt"
            )
            return budget.after_contention(attempt_seconds)

        raise RuntimeError(
            "Database migration failed and cannot be auto-recovered. "
            f"Manual intervention required.\n\nPrisma error:\n{stderr}"
        ) from error

    @staticmethod
    def _log_migration_lock_holders(migration_name: str) -> None:
        """Best-effort log of the sessions holding locks on the tables a timed-out migration touches."""
        try:
            migration_sql: Final = (
                Path(ProxyExtrasDBManager._get_prisma_dir()) / "migrations" / migration_name / "migration.sql"
            ).read_text()
        except OSError:
            return
        relations: Final = sorted(set(re.findall(r'"(LiteLLM_\w+)"', migration_sql)))
        database_url: Final = os.getenv("DATABASE_URL")
        if not relations or not database_url:
            return
        try:
            import psycopg
        except ImportError:
            return
        try:
            with psycopg.connect(
                ProxyExtrasDBManager._strip_prisma_query_params(database_url),
                connect_timeout=10,
                autocommit=True,
                client_encoding="utf8",
                options="-c statement_timeout=5000",
            ) as conn:
                rows: Final = conn.execute(
                    "SELECT l.pid, c.relname, l.mode, a.state, a.application_name, "
                    "date_trunc('second', now() - a.xact_start) "
                    "FROM pg_locks l "
                    "JOIN pg_class c ON c.oid = l.relation "
                    "JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "JOIN pg_stat_activity a ON a.pid = l.pid "
                    "WHERE l.granted AND n.nspname = %s AND c.relname = ANY(%s) AND l.pid <> pg_backend_pid() "
                    "ORDER BY a.xact_start NULLS LAST "
                    "LIMIT 10",
                    (
                        ProxyExtrasDBManager._prisma_schema_param(database_url) or "public",
                        relations,
                    ),
                ).fetchall()
        except psycopg.Error:
            return
        if not rows:
            logger.warning(
                "Migration %s timed out waiting for a lock, but no current lock holder "
                "was found on %s; the holder has likely since committed or rolled back",
                migration_name,
                ", ".join(relations),
            )
            return
        for pid, relname, mode, state, application_name, age in rows:
            logger.warning(
                "Migration %s timed out waiting for a lock on %s held by pid %s "
                "(mode %s, state %s, application %s, transaction open for %s)",
                migration_name,
                relname,
                pid,
                mode,
                state,
                application_name,
                age,
            )

    @staticmethod
    def _mark_migration_applied(name: str) -> None:
        """Roll a failed ledger row back if it is still there, then mark it applied."""
        try:
            ProxyExtrasDBManager._roll_back_migration(name)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass  # may already be rolled-back
        try:
            ProxyExtrasDBManager._resolve_specific_migration(name)
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
        ) as resolve_err:
            # We're called from inside an `except CalledProcessError` handler —
            # re-raising CalledProcessError from here would escape as itself,
            # bypassing proxy_cli.py's `except RuntimeError`.
            raise RuntimeError(
                f"Failed to mark migration {name} as applied "
                f"after idempotent recovery. Manual "
                f"intervention may be required.\n\n"
                f"Detail: {resolve_err}"
            ) from resolve_err

    @staticmethod
    def apply_replica_identity_full_if_requested() -> bool:
        """
        Re-assert REPLICA IDENTITY FULL on LiteLLM's tables when the operator
        opted in via LITELLM_SET_REPLICA_IDENTITY_FULL.

        Prisma leaves new tables at the Postgres default, which logical
        replication consumers reject, so the setting has to be re-applied after
        every migration run rather than once by hand.

        Returns:
            bool: True if the setting was applied, False if it was not
            requested or could not be applied.
        """
        if not str_to_bool(os.getenv(REPLICA_IDENTITY_FULL_ENV_VAR)):
            return False
        try:
            schema_path = ProxyExtrasDBManager._get_prisma_dir() + "/schema.prisma"
            prisma_command = _get_prisma_command()
            prisma_env = _get_prisma_env()
        except OSError as e:
            logger.error(
                "Could not resolve the migrations directory for the REPLICA IDENTITY FULL step, skipping it. Error: %s",
                e,
            )
            return False
        return apply_replica_identity_full(
            schema_path=schema_path,
            prisma_command=prisma_command,
            prisma_env=prisma_env,
        )

    @staticmethod
    def _partial_version_storage(connection: "psycopg.Connection[tuple[object, ...]]", schema: str) -> str | None:
        """A first deployment may create empty storage, but must never reset a surviving version."""
        from psycopg import sql

        agents: Final = sql.Identifier(schema, "LiteLLM_AgentsTable")
        history: Final = sql.Identifier(schema, "LiteLLM_ResourceVersion")
        present: Final = connection.execute(
            """SELECT EXISTS (SELECT FROM pg_attribute WHERE attrelid = to_regclass(%s)
                              AND attname = 'version' AND NOT attisdropped), to_regclass(%s) IS NOT NULL""",
            (agents.as_string(), history.as_string()),
        ).fetchone()
        if present == (True, False):
            if (
                connection.execute(sql.SQL("SELECT 1 FROM {} WHERE version <> 0 LIMIT 1").format(agents)).fetchone()
                is not None
            ):
                return "LiteLLM_ResourceVersion"
        elif present == (False, True):
            if connection.execute(sql.SQL("SELECT 1 FROM {} LIMIT 1").format(history)).fetchone() is not None:
                return "LiteLLM_AgentsTable.version"
        return None

    @staticmethod
    def _resource_version_drift(connection: "psycopg.Connection[tuple[object, ...]]", schema: str) -> str | None:
        """Check existing objects before adoption and require the full schema after migration."""
        import psycopg
        from psycopg import sql

        migration: Final = RESOURCE_VERSION_MIGRATION.parent.name
        catalog: Final = sql.SQL(
            """WITH storage AS (
                   SELECT to_regclass(%s) AS agents, to_regclass(%s) AS history,
                          to_regclass(%s) AS guard, %s AS applied, has_schema_privilege(oid, 'CREATE') AS can_create
                   FROM pg_namespace WHERE nspname = %s
               ), history_columns(name, data_type, required, default_expr) AS (
                   VALUES ('id', 'pg_catalog.text', TRUE, NULL),
                          ('resource_type', 'pg_catalog.text', TRUE, NULL),
                          ('resource_id', 'pg_catalog.text', TRUE, NULL),
                          ('config', 'pg_catalog.jsonb', FALSE, NULL),
                          ('made_from', 'pg_catalog.int4', FALSE, NULL),
                          ('from_proposal', 'pg_catalog.bool', TRUE, 'false'),
                          ('schema_version', 'pg_catalog.int4', TRUE, '1'),
                          ('restored_from', 'pg_catalog.int4', FALSE, NULL),
                          ('version', 'pg_catalog.int4', FALSE, NULL),
                          ('status', 'pg_catalog.text', TRUE, NULL),
                          ('team_id', 'pg_catalog.text', FALSE, NULL),
                          ('review_team_id', 'pg_catalog.text', FALSE, NULL),
                          ('created_by', 'pg_catalog.text', TRUE, NULL),
                          ('decided_by', 'pg_catalog.text', FALSE, NULL),
                          ('note', 'pg_catalog.text', FALSE, NULL),
                          ('created_at', 'pg_catalog.timestamp', TRUE, 'CURRENT_TIMESTAMP'),
                          ('decided_at', 'pg_catalog.timestamp', FALSE, NULL)
               ), expected_checks(name, expression) AS (
                   -- Match pg_get_expr's identifier quoting and type visibility in this session.
                   VALUES ('LiteLLM_ResourceVersion_deployed_has_version',
                           format($$((%%I = 'deployed'::%%s) = (%%I IS NOT NULL))$$,
                                  'status', 'pg_catalog.text'::regtype, 'version')),
                          ('LiteLLM_ResourceVersion_proposed_is_undecided',
                           format($$(((%%I = 'proposed'::%%s) = (%%I IS NULL)) AND ((%%I = 'proposed'::%%s) = (%%I IS NULL)))$$,
                                  'status', 'pg_catalog.text'::regtype, 'decided_by',
                                  'status', 'pg_catalog.text'::regtype, 'decided_at'))
               ), expected_indexes(name, key_columns, is_unique, is_primary) AS (
                   VALUES ('LiteLLM_ResourceVersion_pkey', ARRAY['id'], TRUE, TRUE),
                          ('LiteLLM_ResourceVersion_resource_type_resource_id_version_key',
                           ARRAY['resource_type', 'resource_id', 'version'], TRUE, FALSE),
                          ('LiteLLM_ResourceVersion_status_created_at_id_idx',
                           ARRAY['status', 'created_at', 'id'], FALSE, FALSE),
                          ('LiteLLM_ResourceVersion_review_team_id_idx', ARRAY['review_team_id'], FALSE, FALSE),
                          ('LiteLLM_ResourceVersion_created_by_created_at_idx',
                           ARRAY['created_by', 'created_at'], FALSE, FALSE)
               ), history_indexes AS (
                   SELECT relname, indisvalid, indisready, indpred IS NULL AS unconditional, indisunique, indisprimary,
                          (to_jsonb(i)->>'indnullsnotdistinct')::boolean IS TRUE AS nulls_equal, indnatts,
                          ARRAY(
                              SELECT attname::pg_catalog.text FROM unnest(indkey) WITH ORDINALITY AS key(attnum, position)
                              JOIN pg_attribute a ON a.attrelid = indrelid AND a.attnum = key.attnum
                              -- indclass excludes INCLUDE columns, including on servers without indnkeyatts.
                              WHERE NOT a.attisdropped AND key.position <= cardinality(indclass) ORDER BY key.position
                          ) AS keys
                   FROM storage JOIN pg_index i ON indrelid = history JOIN pg_class ON oid = indexrelid
               ), missing(name) AS (
                   SELECT 'LiteLLM_AgentsTable.version' FROM storage WHERE (applied OR EXISTS (
                       SELECT FROM pg_attribute WHERE attrelid = agents AND attname = 'version' AND NOT attisdropped
                   )) AND NOT EXISTS (
                       SELECT FROM pg_attribute JOIN pg_attrdef ON adrelid = attrelid AND adnum = attnum
                       WHERE attrelid = agents AND atttypid = 'pg_catalog.int4'::regtype
                       AND attname = 'version' AND NOT attisdropped
                       AND attnotnull AND pg_get_expr(adbin, adrelid) = '0'
                   )
                   UNION ALL
                   SELECT 'LiteLLM_ResourceVersion' FROM storage WHERE applied AND history IS NULL
                   UNION ALL
                   SELECT 'LiteLLM_ResourceVersion.' || name FROM history_columns CROSS JOIN storage
                   WHERE history IS NOT NULL AND NOT EXISTS (
                       SELECT FROM pg_attribute LEFT JOIN pg_attrdef ON adrelid = attrelid AND adnum = attnum
                       WHERE attrelid = history AND attname = history_columns.name AND NOT attisdropped
                       AND atttypid = data_type::regtype AND attnotnull = required
                       AND pg_get_expr(adbin, adrelid) IS NOT DISTINCT FROM default_expr
                   )
                   UNION ALL
                   SELECT 'LiteLLM_ResourceVersion.' || a.attname FROM storage
                   JOIN pg_attribute a ON a.attrelid = history
                   WHERE a.attnum > 0 AND NOT a.attisdropped AND a.attnotnull AND NOT a.atthasdef
                   AND a.attidentity = '' AND NOT EXISTS (SELECT FROM history_columns WHERE name = a.attname)
                   UNION ALL
                   -- An extra unique key must allow multiple pending proposals per resource.
                   SELECT relname FROM history_indexes WHERE indisunique
                   AND NOT EXISTS (SELECT FROM expected_indexes WHERE name = relname)
                   AND NOT ('id' = ANY(keys) OR
                            (NOT nulls_equal AND keys @> ARRAY['resource_type', 'resource_id', 'version']))
                   UNION ALL
                   SELECT name FROM expected_checks CROSS JOIN storage
                   LEFT JOIN pg_constraint c ON c.conrelid = history AND c.conname = expected_checks.name
                   WHERE history IS NOT NULL AND (
                       (applied AND (c.oid IS NULL OR NOT c.convalidated))
                       OR (c.oid IS NOT NULL AND (c.contype <> 'c'
                           OR pg_get_expr(c.conbin, c.conrelid) IS DISTINCT FROM expected_checks.expression))
                   )
                   UNION ALL
                   SELECT 'LiteLLM_ResourceVersion_review_team_id_fkey' FROM storage
                   WHERE history IS NOT NULL AND NOT EXISTS (
                       SELECT FROM pg_constraint c
                       JOIN pg_attribute a ON a.attrelid = history AND a.attname = 'review_team_id'
                       JOIN pg_class t ON t.oid = c.confrelid AND t.relname = 'LiteLLM_TeamTable'
                       JOIN pg_attribute k ON k.attrelid = t.oid AND k.attname = 'team_id'
                       WHERE c.conrelid = history AND c.contype = 'f' AND c.convalidated
                         AND c.conkey = ARRAY[a.attnum] AND c.confkey = ARRAY[k.attnum]
                         AND c.confdeltype = 'n' AND c.confupdtype = 'n'
                         AND t.relnamespace = (SELECT relnamespace FROM pg_class WHERE oid = history)
                   )
                   UNION ALL
                   SELECT 'LiteLLM_ResourceVersion_storage_guard' FROM storage
                   WHERE (guard IS NOT NULL OR (applied AND can_create)
                          OR (NOT can_create AND EXISTS (
                              SELECT FROM pg_class WHERE oid IN (agents, history) AND pg_has_role(relowner, 'USAGE')
                          )))
                   AND 2 <> (
                       SELECT count(DISTINCT d.refobjid)
                       FROM pg_rewrite r JOIN pg_depend d ON d.objid = r.oid AND d.classid = 'pg_rewrite'::regclass
                       JOIN pg_attribute a ON a.attrelid = d.refobjid AND a.attnum = d.refobjsubid
                       WHERE r.ev_class = guard AND r.rulename = '_RETURN' AND d.refclassid = 'pg_class'::regclass
                       AND d.refobjid IN (agents, history) AND a.attname = 'version' AND NOT a.attisdropped
                   )
                   UNION ALL
                   SELECT name FROM expected_indexes CROSS JOIN storage
                   -- The migration builds absent secondary indexes, but skips existing names.
                   WHERE (applied OR (is_primary AND history IS NOT NULL)
                          OR to_regclass(format('%%I.%%I', %s::text, name)) IS NOT NULL) AND NOT EXISTS (
                       SELECT FROM history_indexes WHERE relname = expected_indexes.name
                       AND indisvalid AND indisready AND unconditional
                       AND indisunique = is_unique AND indisprimary = is_primary
                       AND NOT nulls_equal AND indnatts = cardinality(key_columns) AND keys = key_columns
                   )
               )
               SELECT name FROM missing ORDER BY name"""
        )
        tables: Final = (
            sql.Identifier(schema, "LiteLLM_AgentsTable").as_string(),
            sql.Identifier(schema, "LiteLLM_ResourceVersion").as_string(),
            sql.Identifier(schema, "LiteLLM_ResourceVersion_storage_guard").as_string(),
        )
        applied: Final = sql.SQL(
            """SELECT FROM {} WHERE migration_name = %s AND finished_at IS NOT NULL
               AND rolled_back_at IS NULL LIMIT 1"""
        ).format(sql.Identifier(schema, "_prisma_migrations"))

        def migration_recorded() -> bool | None:
            try:
                return connection.execute(applied, (migration,)).fetchone() is not None
            except psycopg.errors.UndefinedTable:
                return False
            except psycopg.errors.InsufficientPrivilege:
                return None

        recorded: Final = migration_recorded()
        rows: Final = connection.execute(catalog, (*tables, recorded is not False, schema, schema)).fetchall()
        if not rows and recorded is False:
            partial: Final = ProxyExtrasDBManager._partial_version_storage(connection, schema)
            if partial:
                return (
                    f"Migration {migration} cannot recreate missing {partial} while versioned data survives. "
                    "Restore matching agent and history data from backup before retrying."
                )
        if not rows:
            return None
        if recorded is None:
            ledger: Final = sql.Identifier(schema, "_prisma_migrations").as_string()
            return (
                f"Cannot verify migration {migration}. Grant SELECT on {ledger} "
                "to the upgrade role or set DIRECT_URL to a role that can read it before retrying."
            )
        missing: Final = ", ".join(str(name) for (name,) in rows)
        return (
            f"Migration {migration} has missing or incompatible storage: {missing}. "
            "Stop old schema updates and verify a backup before recovery. Recreating storage cannot restore lost data."
        )

    @staticmethod
    def check_resource_version_storage(env: Mapping[str, str], *, use_migrate: bool) -> None:
        database_url: Final = env.get("DATABASE_URL")
        if not database_url:
            return
        try:
            import psycopg
        except ImportError as exc:
            if not use_migrate:
                raise RuntimeError("Install psycopg to verify resource version storage before prisma db push.") from exc
            logger.warning("Skipping the resource version storage check because psycopg could not be imported.")
            return

        direct_url: Final = ProxyExtrasDBManager._strip_prisma_query_params(env.get("DIRECT_URL") or database_url)
        schema: Final = ProxyExtrasDBManager._prisma_schema_param(database_url) or "public"
        try:
            connection: Final = psycopg.connect(direct_url, connect_timeout=10, autocommit=True, client_encoding="utf8")
        except psycopg.OperationalError as exc:
            if not use_migrate:
                raise RuntimeError(f"Cannot verify resource version storage: {_redact_credentials(str(exc))}") from None
            # Prisma can create a missing database on first deploy.
            logger.warning("Could not connect for the resource version check before migration.")
            return
        try:
            with connection:
                refusal: Final = ProxyExtrasDBManager._resource_version_drift(connection, schema)
        except psycopg.Error as exc:
            raise RuntimeError(f"Cannot verify resource version storage: {_redact_credentials(str(exc))}") from None
        if refusal:
            raise RuntimeError(refusal)

    @staticmethod
    def setup_database(use_migrate: bool = False, use_v2_resolver: bool = False) -> bool:
        """
        Set up the database using either prisma migrate or prisma db push
        Uses migrations from litellm-proxy-extras package

        The request-log indexes in `REQUEST_LOG_INDEXES` are not built here: the
        migration job builds them through `run_migration_job`, and a serving proxy that
        ran the migrations itself starts them through `start_request_log_index_build`
        once it is ready to serve.

        Args:
            use_migrate: Whether to use prisma migrate instead of db push
            use_v2_resolver: Opt into the v2 migration resolver (safer during
                rolling deploys; does not run the diff-and-force recovery
                that causes schema thrashing). Defaults to False for
                backwards compatibility.

        Returns:
            bool: True if setup was successful, False otherwise
        """
        ensure_prisma_toolchain(prisma_command=_get_prisma_command(), prisma_env=_get_prisma_env())
        migrated = ProxyExtrasDBManager._run_migrations(use_migrate=use_migrate, use_v2_resolver=use_v2_resolver)
        if not migrated:
            return False
        ProxyExtrasDBManager.repair_invalid_indexes()
        ProxyExtrasDBManager.apply_replica_identity_full_if_requested()
        return True

    @staticmethod
    def _baseline_refusal(prisma_dir: Path) -> str | None:
        """Why `baseline_current_schema` would refuse this database at boot, None when it would baseline:
        the migrations folder must be the packaged one, then `prisma migrate diff` must find the live
        database and this build's schema.prisma identical."""
        from litellm_proxy_extras.migration_lock import migration_environment
        from litellm_proxy_extras.migration_recovery import has_packaged_history

        if not has_packaged_history(prisma_dir):
            return (
                f"{prisma_dir} is a custom migration history (LITELLM_MIGRATION_DIR), it differs from the "
                "migrations this build ships, and the proxy only baselines onto the packaged history."
            )
        try:
            prisma_toolchain.run_prisma(
                (
                    _get_prisma_command(),
                    "migrate",
                    "diff",
                    "--from-schema-datasource",
                    str(prisma_dir / "schema.prisma"),
                    "--to-schema-datamodel",
                    str(prisma_dir / "schema.prisma"),
                    "--exit-code",
                ),
                timeout=prisma_toolchain.prisma_command_timeout(),
                env=migration_environment(_get_prisma_env()),
            )
        except subprocess.CalledProcessError as exc:
            diff: Final = str(exc.stdout or exc.stderr or exc).strip()
            return f"the schema differs from this build. prisma migrate diff:\n{diff}"
        except subprocess.TimeoutExpired as exc:
            return f"prisma migrate diff did not finish within {exc.timeout} s"
        return None

    @staticmethod
    def migration_dry_run_summary(use_migrate: bool = True) -> tuple[bool, str]:
        """`--check_migrations_against_existing_data`: the pending migrations applied for real on
        DIRECT_URL or DATABASE_URL inside one transaction that is rolled back, so Postgres reports
        what the upgrade would hit. (True, the per-migration timings) when they all apply,
        (False, Postgres's own error) when one does not."""
        import psycopg

        push_summary: Final = (True, "The schema is pushed rather than migrated, there is nothing to dry-run.")
        database_url: Final = os.environ.get("DATABASE_URL")
        if not database_url:
            return (False, "DATABASE_URL is not set.") if use_migrate else push_summary
        direct_url: Final = ProxyExtrasDBManager._strip_prisma_query_params(
            os.environ.get("DIRECT_URL") or database_url
        )
        schema: Final = ProxyExtrasDBManager._prisma_schema_param(database_url) or "public"
        try:
            with psycopg.connect(direct_url, connect_timeout=10, autocommit=True, client_encoding="utf8") as connection:
                refusal: Final = ProxyExtrasDBManager._resource_version_drift(connection, schema)
                if refusal:
                    return (False, refusal)
                if not use_migrate:
                    push_error: Final = resource_version_refusal(connection, schema)
                    return (False, push_error) if push_error else push_summary
                prisma_dir: Final = Path(ProxyExtrasDBManager._get_prisma_dir())
                result: Final = dry_run(
                    connection,
                    schema,
                    prisma_dir / "migrations",
                    baseline_check=lambda: ProxyExtrasDBManager._baseline_refusal(prisma_dir),
                )
        except psycopg.OperationalError as exc:
            return (False, f"Could not reach the database: {_redact_credentials(str(exc))}")
        except psycopg.Error as exc:
            return (False, f"Cannot verify resource version storage: {_redact_credentials(str(exc))}")
        return (result.ok, dry_run_report(result))

    @staticmethod
    def build_request_log_indexes(build: Callable[[str, str], bool] = ensure_request_log_indexes) -> bool:
        """Build the indexes in `REQUEST_LOG_INDEXES` on the writer, in the schema the
        migrations target. Idempotent and never raises; False when an index is still
        missing or invalid, so the migration job reports it and gets rerun instead of
        leaving the table unindexed until the next deploy."""
        database_url: Final = os.environ.get("DATABASE_URL")
        if not database_url:
            return True
        direct_url: Final = ProxyExtrasDBManager._strip_prisma_query_params(
            os.environ.get("DIRECT_URL") or database_url
        )
        schema: Final = ProxyExtrasDBManager._prisma_schema_param(database_url) or "public"
        return build(direct_url, schema)

    @staticmethod
    def run_migration_job(
        use_migrate: bool = False,
        use_v2_resolver: bool = False,
        setup: Callable[[bool, bool], bool] = setup_database,
        build: Callable[[], bool] = build_request_log_indexes,
    ) -> bool:
        """The migration job's whole run: `setup_database`, then the request-log indexes,
        built synchronously so the job exits only once they are in place. False when the
        migrations failed or an index could not be built, so the Job is rerun."""
        return setup(use_migrate, use_v2_resolver) and build()

    @staticmethod
    def start_request_log_index_build(build: Callable[[], bool] = build_request_log_indexes) -> threading.Thread:
        """A serving proxy that ran the migrations itself (schema updates not disabled)
        builds the request-log indexes on a daemon thread, so a long build never delays
        readiness. A build that could not finish is logged and picked up by the next boot
        or the migration job."""
        thread: Final = threading.Thread(target=build, name="litellm-request-log-indexes", daemon=True)
        thread.start()
        return thread

    @staticmethod
    def _run_migrations(use_migrate: bool, use_v2_resolver: bool) -> bool:
        if use_migrate:
            ProxyExtrasDBManager.check_resource_version_storage(os.environ, use_migrate=True)
        if use_v2_resolver:
            logger.info("Using v2 migration resolver (--use_v2_migration_resolver)")
            return ProxyExtrasDBManager._setup_database_v2(use_migrate=use_migrate)

        schema_path = ProxyExtrasDBManager._get_prisma_dir() + "/schema.prisma"
        for attempt in range(4):
            original_dir = os.getcwd()
            migrations_dir = ProxyExtrasDBManager._get_prisma_dir()
            os.chdir(migrations_dir)

            try:
                if use_migrate:
                    logger.info("Running prisma migrate deploy")
                    try:
                        # Set migrations directory for Prisma
                        result = prisma_toolchain.run_prisma(
                            [_get_prisma_command(), "migrate", "deploy"],
                            timeout=prisma_migrate_deploy_timeout(),
                            env=_get_prisma_env(),
                        )
                        logger.info(f"prisma migrate deploy stdout: {result.stdout}")

                        logger.info("prisma migrate deploy completed")

                        # Skip sanity check when deploy reports no pending migrations —
                        # DB already matches schema, no drift to correct.
                        if "No pending migrations to apply" in result.stdout:
                            logger.info("No pending migrations — skipping post-migration sanity check")
                            return True

                        # Run sanity check to ensure DB matches schema
                        logger.info("Running post-migration sanity check...")
                        ProxyExtrasDBManager._resolve_all_migrations(
                            migrations_dir, schema_path, mark_all_applied=False
                        )
                        logger.info("✅ Post-migration sanity check completed")
                        return True
                    except subprocess.CalledProcessError as e:
                        stderr: Final = str(e.stderr or "")
                        logger.info(f"prisma db error: {stderr}, e: {e.stdout}")
                        if "P3009" in stderr:
                            # Extract the failed migration name from the error message
                            migration_match = re.search(r"`(\d+_.*)` migration", stderr)
                            if migration_match:
                                failed_migration = migration_match.group(1)
                                if ProxyExtrasDBManager._is_idempotent_error(stderr):
                                    logger.info(
                                        f"Migration {failed_migration} failed due to idempotent error (e.g., column already exists), resolving as applied"
                                    )
                                    try:
                                        ProxyExtrasDBManager._roll_back_migration(failed_migration)
                                    except (
                                        subprocess.CalledProcessError,
                                        subprocess.TimeoutExpired,
                                    ) as rollback_err:
                                        logger.warning(
                                            f"Failed to roll back migration {failed_migration}: {rollback_err}. "
                                            f"It may already be in a rolled-back state."
                                        )
                                    try:
                                        ProxyExtrasDBManager._resolve_specific_migration(failed_migration)
                                        logger.info(
                                            f"✅ Migration {failed_migration} resolved, retrying to apply remaining migrations"
                                        )
                                    except (
                                        subprocess.CalledProcessError,
                                        subprocess.TimeoutExpired,
                                    ) as resolve_err:
                                        logger.warning(f"Failed to resolve migration {failed_migration}: {resolve_err}")
                                    # Apply any schema drift not covered by the marked-as-applied migration
                                    ProxyExtrasDBManager._resolve_all_migrations(
                                        migrations_dir,
                                        schema_path,
                                        mark_all_applied=False,
                                    )
                                else:
                                    logger.info(f"Found failed migration: {failed_migration}, marking as rolled back")
                                    # Mark the failed migration as rolled back
                                    prisma_toolchain.run_prisma(
                                        [
                                            _get_prisma_command(),
                                            "migrate",
                                            "resolve",
                                            "--rolled-back",
                                            failed_migration,
                                        ],
                                        timeout=prisma_command_timeout(),
                                        env=_get_prisma_env(),
                                    )
                                    logger.info(f"✅ Migration {failed_migration} marked as rolled back... retrying")
                        elif "P3005" in stderr and "database schema is not empty" in stderr:
                            logger.info(
                                "Database schema is not empty, creating baseline migration. In read-only file system, please set an environment variable `LITELLM_MIGRATION_DIR` to a writable directory to enable migrations. Learn more - https://docs.litellm.ai/docs/proxy/prod#read-only-file-system"
                            )
                            ProxyExtrasDBManager.raise_if_customer_member_budget_rename_pending()
                            ProxyExtrasDBManager._create_baseline_migration(schema_path)
                            logger.info("Baseline migration created, resolving all migrations")
                            ProxyExtrasDBManager._resolve_all_migrations(migrations_dir, schema_path)
                            logger.info("✅ All migrations resolved.")
                            return True
                        elif "P3018" in stderr:
                            # Check if this is a permission error or idempotent error
                            if ProxyExtrasDBManager._is_permission_error(stderr):
                                # Permission errors should NOT be marked as applied
                                # Extract migration name for logging
                                migration_match = re.search(r"Migration name: (\d+_.*)", stderr)
                                migration_name = migration_match.group(1) if migration_match else "unknown"

                                logger.error(
                                    f"❌ Migration {migration_name} failed due to insufficient permissions. "
                                    f"Please check database user privileges. Error: {stderr}"
                                )

                                # Mark as rolled back and exit with error
                                if migration_match:
                                    try:
                                        ProxyExtrasDBManager._roll_back_migration(migration_name)
                                        logger.info(f"Migration {migration_name} marked as rolled back")
                                    except Exception as rollback_error:
                                        logger.warning(f"Failed to mark migration as rolled back: {rollback_error}")

                                # Re-raise the error to prevent silent failures
                                raise RuntimeError(
                                    f"Migration failed due to permission error. Migration {migration_name} "
                                    f"was NOT applied. Please grant necessary database permissions and retry."
                                ) from e

                            elif ProxyExtrasDBManager._is_idempotent_error(stderr):
                                # Idempotent errors mean the migration has effectively been applied
                                logger.info(
                                    "Migration failed due to idempotent error (e.g., column already exists), "
                                    "resolving as applied"
                                )
                                # Extract the migration name from the error message
                                migration_match = re.search(r"Migration name: (\d+_.*)", stderr)
                                if migration_match:
                                    migration_name = migration_match.group(1)
                                    try:
                                        logger.info(f"Rolling back migration {migration_name}")
                                        ProxyExtrasDBManager._roll_back_migration(migration_name)
                                    except (
                                        subprocess.CalledProcessError,
                                        subprocess.TimeoutExpired,
                                    ) as rollback_err:
                                        logger.warning(
                                            f"Failed to roll back migration {migration_name}: {rollback_err}. "
                                            f"It may already be in a rolled-back state."
                                        )
                                    try:
                                        logger.info(
                                            f"Resolving migration {migration_name} that failed "
                                            f"due to existing schema objects"
                                        )
                                        ProxyExtrasDBManager._resolve_specific_migration(migration_name)
                                        logger.info(
                                            f"✅ Migration {migration_name} resolved, "
                                            f"retrying to apply remaining migrations"
                                        )
                                    except (
                                        subprocess.CalledProcessError,
                                        subprocess.TimeoutExpired,
                                    ) as resolve_err:
                                        logger.warning(f"Failed to resolve migration {migration_name}: {resolve_err}")
                                    # Apply any schema drift not covered by the marked-as-applied migration
                                    ProxyExtrasDBManager._resolve_all_migrations(
                                        migrations_dir,
                                        schema_path,
                                        mark_all_applied=False,
                                    )
                            else:
                                # Unknown P3018 error - log and re-raise for safety
                                logger.warning(
                                    f"P3018 error encountered but could not classify "
                                    f"as permission or idempotent error. "
                                    f"Error: {stderr}"
                                )
                                raise
                        else:
                            logger.error(
                                "prisma migrate deploy failed with an error the resolver does not handle: "
                                f"{_redact_credentials(stderr)}"
                            )
                else:
                    if ProxyExtrasDBManager.spend_logs_is_partitioned():
                        raise RuntimeError(PARTITIONED_SPEND_LOGS_PUSH_ERROR)
                    # Use prisma db push with increased timeout
                    ProxyExtrasDBManager.raise_if_lens_rename_pending()
                    ProxyExtrasDBManager.raise_if_customer_member_budget_rename_pending()
                    push_schema(_get_prisma_command(), timeout=prisma_command_timeout(), env=_get_prisma_env())
                    return True
            except subprocess.TimeoutExpired:
                logger.error(
                    "Attempt %s timed out. Raise %s if this database needs longer to apply its schema.",
                    attempt + 1,
                    PRISMA_MIGRATE_DEPLOY_TIMEOUT_ENV_VAR if use_migrate else PRISMA_COMMAND_TIMEOUT_ENV_VAR,
                )
                time.sleep(random.randrange(5, 15))
            except subprocess.CalledProcessError as e:
                attempts_left = 3 - attempt
                retry_msg = f" Retrying... ({attempts_left} attempts left)" if attempts_left > 0 else ""
                stderr_detail: Final = f" stderr: {_redact_credentials(str(e.stderr))}" if e.stderr else ""
                logger.error(
                    f"The process failed to execute. Details: {_redact_command_error(e)}.{stderr_detail}{retry_msg}"
                )
                time.sleep(random.randrange(5, 15))
            finally:
                os.chdir(original_dir)
        return False
