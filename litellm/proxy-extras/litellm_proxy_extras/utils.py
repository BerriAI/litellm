import glob
import hashlib
import os
import random
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

from litellm_proxy_extras import prisma_toolchain, sql_migrations
from litellm_proxy_extras._logging import logger
from litellm_proxy_extras._redaction import _redact_credentials
from litellm_proxy_extras.migration_connection import ClientIdentityError, libpq_url, strip_prisma_query_params
from litellm_proxy_extras.migration_dry_run import dry_run
from litellm_proxy_extras.migration_dry_run import report as dry_run_report
from litellm_proxy_extras.migration_lock import (
    PRISMA_LOCK,
    MigrationConnectionError,
    MissingDatabase,
    held_migration_lock,
    migration_environment,
    migration_lock,
    missing_database,
)
from litellm_proxy_extras.migration_policy import LEGACY_BASELINE, newer_than_build, unrecognized_history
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
    from typing_extensions import LiteralString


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


INDEX_REPAIR_ADVISORY_LOCK_KEY: Final = int.from_bytes(b"litellm", "big")
_TRANSIENT_INDEX_SUFFIX_RE: Final = re.compile(r"_cc(?:new|old)\d*$")
_PARTITIONED_SPEND_LOGS_SQL: Final = (
    "SELECT 1 "
    "FROM pg_partitioned_table pt "
    "JOIN pg_class c ON c.oid = pt.partrelid "
    "JOIN pg_namespace n ON n.oid = c.relnamespace "
    "WHERE c.relname = 'LiteLLM_SpendLogs' "
    "  AND n.nspname = %s"
)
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
    "proxy without --use_prisma_db_push so it uses the SQL migration runner, which only "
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
    @contextmanager
    def _migration_target(*, direct: bool = True) -> Iterator[tuple[str, str]]:
        database_url: Final = os.environ.get("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is required for migrations")
        writer: Final = os.environ.get("DIRECT_URL") if direct else None
        with libpq_url(writer or database_url) as url:
            yield url, ProxyExtrasDBManager._prisma_schema_param(database_url) or "public"

    @staticmethod
    def _engine_urls() -> tuple[str, str | None]:
        database_url: Final = os.environ.get("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is required for migrations")
        return database_url, os.environ.get("DIRECT_URL") or None

    @staticmethod
    def _deploy_sql_migrations(migrations_dir: str) -> int:
        database_url, direct_url = ProxyExtrasDBManager._engine_urls()
        return sql_migrations.deploy(
            database_url, Path(migrations_dir) / "migrations", prisma_migrate_deploy_timeout(), direct_url=direct_url
        )

    @staticmethod
    def _recover_migration(migrations_dir: str, name: str, started_at: str | None, *, legacy: bool = False) -> bool:
        database_url, direct_url = ProxyExtrasDBManager._engine_urls()
        return sql_migrations.recover(
            database_url, Path(migrations_dir) / "migrations", name, started_at, legacy=legacy, direct_url=direct_url
        )

    @staticmethod
    def _baseline_snapshot() -> tuple[str, str]:
        env: Final = migration_environment(_get_prisma_env())
        result: Final = prisma_toolchain.schema_diff(
            _get_prisma_command(), ("--from-empty", "--to-url", env["DATABASE_URL"], "--script"), env
        )
        return LEGACY_BASELINE, hashlib.sha256(result.stdout.encode("utf-8")).hexdigest()

    @staticmethod
    def _get_migration_names(migrations_dir: str) -> list[str]:
        """Get all migration directory names from the migrations folder"""
        migration_paths = glob.glob(f"{migrations_dir}/migrations/*/migration.sql")
        logger.info(f"Found {len(migration_paths)} migrations at {migrations_dir}")
        return [Path(p).parent.name for p in migration_paths]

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
    def _execute_in_schema(
        connection: "psycopg.Connection[tuple[object, ...]]", schema: str, script: str, *, atomic: bool = False
    ) -> None:
        from psycopg import sql

        connection.execute(sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema)))
        connection.execute("SELECT set_config('statement_timeout', %s, true)", (f"{prisma_command_timeout()}s",))
        if atomic:
            sql_migrations.execute_atomically(connection, script)
        else:
            connection.execute(script.encode("utf-8"))

    @staticmethod
    def _execute_schema_sql(script: str) -> None:
        import psycopg

        with (
            ProxyExtrasDBManager._migration_target() as (url, schema),
            psycopg.connect(url, connect_timeout=10, client_encoding="utf8") as connection,
        ):
            ProxyExtrasDBManager._execute_in_schema(connection, schema, script)

    @staticmethod
    def _resolve_all_migrations(
        migrations_dir: str, schema_path: str, mark_all_applied: bool = True, *, snapshot: bool = False
    ) -> None:
        import psycopg
        import sqlparse
        from psycopg import sql

        from litellm_proxy_extras.migration_recovery import migration_files, record_baseline

        with ProxyExtrasDBManager._migration_target() as (url, schema), migration_lock(url, PRISMA_LOCK) as coordinator:
            history: Final = Path(migrations_dir)
            if mark_all_applied:
                if sql_migrations.ledger_state(coordinator.connection, schema) == "populated":
                    return
                ProxyExtrasDBManager.raise_if_customer_member_budget_rename_pending(target=(url, schema))
                ProxyExtrasDBManager.raise_if_lens_rename_pending(target=(url, schema))
            else:
                rows: Final = coordinator.connection.execute(
                    sql.SQL("SELECT migration_name FROM {} WHERE rolled_back_at IS NULL").format(
                        sql.Identifier(schema, "_prisma_migrations")
                    )
                ).fetchall()
                unknown: Final = unrecognized_history(
                    ProxyExtrasDBManager._get_migration_names(migrations_dir), (str(row[0]) for row in rows)
                )
                if unknown:
                    logger.warning(
                        "Skipping legacy schema reconciliation because this build lacks migration %s", unknown[0]
                    )
                    return
            snapshot_entry: Final = (
                (ProxyExtrasDBManager._baseline_snapshot(),)
                if snapshot and not (history / "migrations" / LEGACY_BASELINE / "migration.sql").is_file()
                else ()
            )
            env: Final = migration_environment(_get_prisma_env())
            try:
                result: Final = prisma_toolchain.schema_diff(
                    _get_prisma_command(),
                    ("--from-url", env["DATABASE_URL"], "--to-schema-datamodel", schema_path, "--script"),
                    env,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Schema reconciliation timed out after {exc.timeout} seconds") from None
            except subprocess.CalledProcessError as exc:
                detail: Final = exc.stderr or exc.stdout or _redact_command_error(exc)
                raise RuntimeError(f"Schema reconciliation failed: {_redact_credentials(str(detail))}") from None
            partitioned: Final = coordinator.connection.execute(_PARTITIONED_SPEND_LOGS_SQL, (schema,)).fetchone()
            drift: Final = ProxyExtrasDBManager._filter_migration_job_owned_drift(
                result.stdout, partitioned is not None
            )
            if drift.strip():
                transactional: Final = "\n".join(
                    statement
                    for statement in sqlparse.split(drift)
                    if _without_sql_comments(statement).upper() not in ("BEGIN;", "COMMIT;")
                )
                try:
                    ProxyExtrasDBManager._execute_in_schema(coordinator.connection, schema, transactional, atomic=True)
                except psycopg.Error as exc:
                    raise RuntimeError(f"Failed to apply schema drift: {_redact_credentials(str(exc))}") from None
            if mark_all_applied:
                record_baseline(coordinator.connection, schema, snapshot_entry + migration_files(history))

    @staticmethod
    def _legacy_schema_object_exists(
        query: "LiteralString", subject: str, connect: LensCheckConnect | None, target: tuple[str, str] | None
    ) -> bool:
        database_url: Final = os.environ.get("DATABASE_URL")
        if not database_url:
            return False
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(f"Install psycopg to verify {subject} data safety before prisma db push.") from exc
        target_context: Final = (
            nullcontext(target) if target is not None else ProxyExtrasDBManager._migration_target(direct=False)
        )
        open_connection: Final = connect if connect is not None else psycopg.connect
        try:
            with (
                target_context as (url, schema),
                open_connection(url, connect_timeout=10, autocommit=True, client_encoding="utf8") as connection,
            ):
                return connection.execute(query, (schema,)).fetchone() is not None
        except (psycopg.Error, ClientIdentityError) as exc:
            raise RuntimeError(
                f"Cannot verify {subject} data safety; refusing prisma db push. "
                f"The database check failed: {_redact_credentials(str(exc)).strip()}"
            ) from exc

    @staticmethod
    def raise_if_lens_rename_pending(
        connect: LensCheckConnect | None = None, *, target: tuple[str, str] | None = None
    ) -> None:
        if ProxyExtrasDBManager._legacy_schema_object_exists(
            "SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname=%s AND c.relname IN ('LiteLLM_Engine', 'LiteLLM_EngineRun', 'LiteLLM_EngineWorker') "
            "LIMIT 1",
            "Lens",
            connect,
            target,
        ):
            raise RuntimeError(
                "Legacy Lens tables exist. prisma db push would drop saved Lens data. "
                "Apply the shipped 20261001100000_rename_lens migration to this database schema before retrying. "
                "Deployments using migration history can upgrade without --use_prisma_db_push instead."
            )

    @staticmethod
    def raise_if_customer_member_budget_rename_pending(
        connect: LensCheckConnect | None = None, *, target: tuple[str, str] | None = None
    ) -> None:
        if ProxyExtrasDBManager._legacy_schema_object_exists(
            "SELECT 1 FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid "
            "JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname=%s AND c.relname='LiteLLM_CustomerMemberTable' "
            "AND a.attname='budget_template_id' AND NOT a.attisdropped LIMIT 1",
            "customer member budget",
            connect,
            target,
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

        try:
            with (
                ProxyExtrasDBManager._migration_target(direct=False) as (url, schema),
                psycopg.connect(url, connect_timeout=10, autocommit=True, client_encoding="utf8") as conn,
            ):
                row = conn.execute(_PARTITIONED_SPEND_LOGS_SQL, (schema,)).fetchone()
        except (psycopg.DatabaseError, ClientIdentityError):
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

    _strip_prisma_query_params = staticmethod(strip_prisma_query_params)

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

        from psycopg import sql

        known = set(ProxyExtrasDBManager._get_migration_names(migrations_dir))

        try:
            # autocommit=True keeps the SELECT outside a transaction. Without
            # it, psycopg3's `with conn` calls COMMIT on clean exit — which
            # fails after `UndefinedTable` (fresh DB) leaves the transaction
            # in an aborted state.
            with (
                ProxyExtrasDBManager._migration_target() as (url, schema),
                psycopg.connect(url, connect_timeout=10, autocommit=True, client_encoding="utf8") as conn,
            ):
                try:
                    rows = conn.execute(
                        sql.SQL(
                            "SELECT migration_name FROM {} WHERE finished_at IS NOT NULL AND rolled_back_at IS NULL"
                        ).format(sql.Identifier(schema, "_prisma_migrations"))
                    ).fetchall()
                except psycopg.errors.UndefinedTable:
                    return
        except (psycopg.DatabaseError, ClientIdentityError):
            # Swallow connection failures AND any other DB-layer error
            # (e.g. InsufficientPrivilege if the runtime user lacks SELECT
            # on _prisma_migrations). This is an informational check —
            # never block startup on it.
            return

        newer: Final = newer_than_build(known, (str(row[0]) for row in rows))
        if not newer:
            return
        logger.warning(
            "Database has %d migration(s) applied that are NEWER than any "
            "migration this LiteLLM version ships. This usually means the "
            "database was migrated by a newer LiteLLM deployment. Some API "
            "endpoints may fail because this proxy's Prisma client does not "
            "know about those schema changes. Consider upgrading this "
            "deployment. Unknown: %s",
            len(newer),
            ", ".join(newer[:5]) + (" ..." if len(newer) > 5 else ""),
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

        try:
            with (
                ProxyExtrasDBManager._migration_target() as (url, schema),
                psycopg.connect(url, connect_timeout=10, autocommit=True, client_encoding="utf8") as conn,
            ):
                conn.execute("SET statement_timeout = 0")
                conn.execute(sql.SQL("SET lock_timeout = {}").format(sql.Literal(lock_timeout)))
                found: Final = ProxyExtrasDBManager._invalid_litellm_indexes(conn, schema)
                if not found:
                    return True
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
                repair_one: Final = repair or ProxyExtrasDBManager._repair_index
                repaired: Final = all(
                    ProxyExtrasDBManager._repair_under_migration_lock(conn, schema, index, repair_one)
                    for index in found
                )
                if not repaired:
                    return False
                remaining: Final = ProxyExtrasDBManager._invalid_litellm_indexes(conn, schema)
        except (psycopg.Error, ClientIdentityError) as e:
            logger.warning(
                "Could not check for invalid indexes, will retry on the next database setup run. Error: %s",
                _redact_credentials(str(e)),
            )
            return False
        return not remaining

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
        from litellm_proxy_extras.migration_recovery import baseline_current_schema

        migrations_dir: Final = ProxyExtrasDBManager._get_prisma_dir()

        def baseline_existing(directory: str) -> None:
            with (
                ProxyExtrasDBManager._migration_target() as (lock_url, schema),
                migration_lock(lock_url) as coordinator,
            ):
                baseline_current_schema(
                    coordinator,
                    schema,
                    Path(directory),
                    _get_prisma_command(),
                    migration_environment(_get_prisma_env()),
                )

        ProxyExtrasDBManager._warn_if_db_ahead_of_head(migrations_dir)
        while not ProxyExtrasDBManager._run_database_v2(True, baseline_existing, migrations_dir):
            continue
        return True

    @staticmethod
    def _run_database_v2(
        use_migrate: bool,
        baseline_existing: Callable[[str], None] | None = None,
        directory: str | None = None,
    ) -> bool:
        migrations_dir: Final = directory or ProxyExtrasDBManager._get_prisma_dir()
        if not use_migrate:
            try:
                ProxyExtrasDBManager._push_schema(migrations_dir)
                return True
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError(f"prisma db push failed. Detail: {exc}") from exc

        for attempt in range(MAX_MIGRATE_DEPLOY_ATTEMPTS):
            try:
                ProxyExtrasDBManager._deploy_sql_migrations(migrations_dir)
                return True
            except sql_migrations.ExistingSchema:
                if baseline_existing is None:
                    raise
                baseline_existing(migrations_dir)
                return False
            except sql_migrations.UnfinishedMigration as exc:
                if ProxyExtrasDBManager._recover_migration(migrations_dir, exc.name, exc.started_at):
                    if attempt + 1 == MAX_MIGRATE_DEPLOY_ATTEMPTS:
                        return False
                    continue
                raise RuntimeError(
                    "Migration completion could not be verified. LiteLLM startup has stopped.\n\n"
                    f"The `{exc.name}` migration started at {exc.started_at} failed. {exc.logs}\n\n"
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
                    "If the outcome remains uncertain, leave migration history unchanged and contact your database "
                    "administrator. Repeated restarts alone will not resolve this state."
                ) from exc
            except sql_migrations.MigrationFailed as exc:
                if exc.sqlstate == "42501":
                    raise RuntimeError(f"Database migration failed due to insufficient permissions. {exc}") from exc
                if exc.sqlstate == "55P03":
                    logger.warning("Migration %s timed out waiting for a table lock", exc.name)
                    ProxyExtrasDBManager._log_migration_lock_holders(exc.name)
                if exc.sqlstate not in ("55P03", "40P01", "57014"):
                    if ProxyExtrasDBManager._recover_migration(migrations_dir, exc.name, None):
                        return False
                    raise RuntimeError(f"Database migration failed and cannot be auto-recovered. {exc}") from exc
                logger.warning(
                    "Retrying migration %s after PostgreSQL error %s: %s", exc.name, exc.sqlstate, exc.detail
                )
            except TimeoutError:
                logger.warning("SQL migration attempt %s timed out", attempt + 1)
            if attempt + 1 < MAX_MIGRATE_DEPLOY_ATTEMPTS:
                time.sleep(random.randrange(5, 15))
        raise RuntimeError(
            f"Database migration failed after {MAX_MIGRATE_DEPLOY_ATTEMPTS} attempts that made no progress. "
            "Check database connectivity, load and _prisma_migrations ledger state. "
            "If a migration hit SET LOCAL lock_timeout, check for long-running transactions on the migrated tables. "
            f"Raise {PRISMA_MIGRATE_DEPLOY_TIMEOUT_ENV_VAR} if the attempts timed out."
        )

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
            with (
                ProxyExtrasDBManager._migration_target(direct=False) as (url, schema),
                psycopg.connect(
                    url,
                    connect_timeout=10,
                    autocommit=True,
                    client_encoding="utf8",
                    options="-c statement_timeout=5000",
                ) as conn,
            ):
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
                    (schema, relations),
                ).fetchall()
        except (psycopg.Error, ClientIdentityError):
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
        return apply_replica_identity_full(ProxyExtrasDBManager._execute_schema_sql)

    @staticmethod
    def setup_database(use_migrate: bool = False, use_v2_resolver: bool = False) -> bool:
        """
        Apply the packaged SQL migrations or push schema.prisma.
        Uses migrations from litellm-proxy-extras package

        The request-log indexes in `REQUEST_LOG_INDEXES` are not built here: the
        migration job builds them through `run_migration_job`, and a serving proxy that
        ran the migrations itself starts them through `start_request_log_index_build`
        once it is ready to serve.

        Args:
            use_migrate: Whether to apply SQL migrations instead of db push
            use_v2_resolver: Opt into the v2 migration resolver (safer during
                rolling deploys; does not run the diff-and-force recovery
                that causes schema thrashing). Defaults to False for
                backwards compatibility.

        Returns:
            bool: True if setup was successful, False otherwise
        """
        if not use_migrate:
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
            prisma_toolchain.schema_diff(
                _get_prisma_command(),
                (
                    "--from-schema-datasource",
                    str(prisma_dir / "schema.prisma"),
                    "--to-schema-datamodel",
                    str(prisma_dir / "schema.prisma"),
                    "--exit-code",
                ),
                migration_environment(_get_prisma_env()),
            )
        except subprocess.CalledProcessError as exc:
            detail: Final = _redact_credentials(str(exc.stdout or exc.stderr or _redact_command_error(exc))).strip()
            reason: Final = (
                "the schema differs from this build" if exc.returncode == 2 else "schema verification failed"
            )
            return f"{reason}. prisma migrate diff:\n{detail}"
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

        if not use_migrate:
            return (True, "The schema is pushed rather than migrated, there is nothing to dry-run.")
        database_url: Final = os.environ.get("DATABASE_URL")
        if not database_url:
            return (False, "DATABASE_URL is not set.")
        prisma_dir: Final = Path(ProxyExtrasDBManager._get_prisma_dir())
        try:
            with (
                ProxyExtrasDBManager._migration_target() as (url, schema),
                psycopg.connect(url, connect_timeout=10, autocommit=True, client_encoding="utf8") as connection,
            ):
                result: Final = dry_run(
                    connection,
                    schema,
                    prisma_dir / "migrations",
                    baseline_check=lambda: ProxyExtrasDBManager._baseline_refusal(prisma_dir),
                )
        except psycopg.OperationalError as exc:
            return (False, f"Could not reach the database: {_redact_credentials(str(exc))}")
        except (psycopg.Error, sql_migrations.InvalidMigrationHistory, ClientIdentityError, OSError) as exc:
            return (False, _redact_credentials(str(exc)))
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
        try:
            with ProxyExtrasDBManager._migration_target() as (url, schema):
                return build(url, schema)
        except ClientIdentityError as exc:
            logger.warning("Could not build request log indexes: %s", _redact_credentials(str(exc)))
            return False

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
    def _push_schema(migrations_dir: str) -> None:
        ProxyExtrasDBManager.raise_if_lens_rename_pending()
        ProxyExtrasDBManager.raise_if_customer_member_budget_rename_pending()
        if ProxyExtrasDBManager.spend_logs_is_partitioned():
            raise RuntimeError(PARTITIONED_SPEND_LOGS_PUSH_ERROR)
        prisma_toolchain.run_prisma(
            [
                _get_prisma_command(),
                "db",
                "push",
                "--accept-data-loss",
                "--schema",
                str(Path(migrations_dir) / "schema.prisma"),
            ],
            timeout=prisma_command_timeout(),
            stdout=None,
            stderr=None,
            env=_get_prisma_env(),
        )

    @staticmethod
    def _create_missing_database(name: str) -> None:
        import psycopg
        from psycopg import sql

        def maintenance_connection(url: str) -> psycopg.Connection[tuple[object, ...]]:
            if name != "postgres":
                try:
                    return psycopg.connect(url, dbname="postgres", connect_timeout=10, autocommit=True)
                except psycopg.Error as exc:
                    if missing_database(exc) != "postgres":
                        raise
            return psycopg.connect(url, dbname="template1", connect_timeout=10, autocommit=True)

        try:
            with ProxyExtrasDBManager._migration_target() as (url, _), maintenance_connection(url) as admin:
                if admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone():
                    return
                try:
                    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
                except (psycopg.errors.DuplicateDatabase, psycopg.errors.UniqueViolation):
                    if admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone() is None:
                        raise
        except psycopg.Error as exc:
            raise MigrationConnectionError(_redact_credentials(str(exc))) from None

    @staticmethod
    def _legacy_deploy(migrations_dir: str) -> bool:
        schema_path: Final = str(Path(migrations_dir) / "schema.prisma")
        try:
            applied: Final = ProxyExtrasDBManager._deploy_sql_migrations(migrations_dir)
        except MissingDatabase as exc:
            ProxyExtrasDBManager._create_missing_database(exc.name)
            return False
        except sql_migrations.ExistingSchema:
            ProxyExtrasDBManager._resolve_all_migrations(migrations_dir, schema_path, snapshot=True)
            return False
        except sql_migrations.UnfinishedMigration as exc:
            if not ProxyExtrasDBManager._recover_migration(migrations_dir, exc.name, exc.started_at, legacy=True):
                raise RuntimeError(
                    f"Migration {exc.name} has SQL whose completion cannot be verified. Inspect its migration history. "
                    f"{exc.logs}"
                ) from exc
            return False
        except sql_migrations.MigrationFailed as exc:
            if exc.sqlstate == "42501":
                raise RuntimeError(f"Migration {exc.name} failed due to insufficient permissions. {exc}") from exc
            raise
        if applied:
            try:
                ProxyExtrasDBManager._resolve_all_migrations(migrations_dir, schema_path, mark_all_applied=False)
            except MigrationConnectionError as exc:
                raise RuntimeError(f"Schema reconciliation failed: {exc}") from None
        return True

    @staticmethod
    def _log_legacy_failure(
        exc: subprocess.CalledProcessError | sql_migrations.MigrationFailed, remaining: int
    ) -> None:
        detail: Final = (
            f"{_redact_command_error(exc)}. {_redact_credentials(str(exc.stderr))}"
            if isinstance(exc, subprocess.CalledProcessError)
            else f"P3018: {exc}"
        )
        retry: Final = f" Retrying... ({remaining} attempts left)" if remaining else ""
        logger.error("The process failed to execute. Details: %s.%s", detail, retry)

    @staticmethod
    def _run_migrations(use_migrate: bool, use_v2_resolver: bool) -> bool:
        if use_v2_resolver:
            return ProxyExtrasDBManager._setup_database_v2(use_migrate=use_migrate)
        directory: Final = ProxyExtrasDBManager._get_prisma_dir()
        for attempt in range(MAX_MIGRATE_DEPLOY_ATTEMPTS):
            try:
                if not use_migrate:
                    ProxyExtrasDBManager._push_schema(directory)
                    return True
                if ProxyExtrasDBManager._legacy_deploy(directory):
                    return True
                continue
            except (TimeoutError, subprocess.TimeoutExpired):
                logger.error(
                    "Attempt %s timed out. Raise %s if this database needs longer to apply its schema.",
                    attempt + 1,
                    PRISMA_MIGRATE_DEPLOY_TIMEOUT_ENV_VAR if use_migrate else PRISMA_COMMAND_TIMEOUT_ENV_VAR,
                )
            except MigrationConnectionError as exc:
                logger.error("%s", _redact_credentials(str(exc)))
            except (subprocess.CalledProcessError, sql_migrations.MigrationFailed) as exc:
                ProxyExtrasDBManager._log_legacy_failure(exc, MAX_MIGRATE_DEPLOY_ATTEMPTS - attempt - 1)
            if attempt + 1 < MAX_MIGRATE_DEPLOY_ATTEMPTS:
                time.sleep(random.randrange(5, 15))
        return False
