import os
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Final

from litellm_proxy_extras import sql_migrations
from litellm_proxy_extras._logging import logger
from litellm_proxy_extras._redaction import _redact_credentials


def str_to_bool(value: str | None) -> bool:
    if value is None:
        return False
    return value.lower() in ("true", "1", "t", "y", "yes")


def legacy_resolver_requested(use_v2_migration_resolver: str | None) -> bool:
    """`USE_V2_MIGRATION_RESOLVER` set to a false value, which used to select the removed legacy resolver."""
    return use_v2_migration_resolver is not None and use_v2_migration_resolver.strip().lower() in (
        "false",
        "0",
        "f",
        "n",
        "no",
    )


def removed_migration_setting(*, db_push: bool, legacy_resolver: bool) -> str | None:
    """Why startup refuses a migration option LiteLLM no longer has, or None when none is set."""
    if db_push:
        return (
            "--use_prisma_db_push (USE_PRISMA_DB_PUSH) was removed: startup always applies the SQL migrations "
            "LiteLLM ships. Remove the option. A database that was only ever pushed has no migration history, so "
            f"baseline it first. {sql_migrations.baseline_required()}"
        )
    if legacy_resolver:
        return (
            "The legacy migration resolver (--use_legacy_migration_resolver or USE_V2_MIGRATION_RESOLVER=false) "
            "was removed together with schema drift repair. Remove the option, startup applies the SQL migrations "
            "with the default resolver."
        )
    return None


REPLICA_IDENTITY_FULL_ENV_VAR: Final = "LITELLM_SET_REPLICA_IDENTITY_FULL"
INDEX_REPAIR_LOCK_TIMEOUT_SECONDS: Final = 30.0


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
    def _engine_urls() -> tuple[str, str | None]:
        database_url: Final = os.environ.get("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is required for migrations")
        return database_url, os.environ.get("DIRECT_URL") or None

    @staticmethod
    def repair_invalid_indexes(lock_timeout: float = INDEX_REPAIR_LOCK_TIMEOUT_SECONDS) -> bool:
        """Rebuild LiteLLM indexes an interrupted CREATE INDEX CONCURRENTLY left INVALID, in the schema
        DATABASE_URL names, over DIRECT_URL when set. Never raises: True when no invalid index remains, False
        when the repair was skipped or failed and will be retried on the next database setup run."""
        if not os.getenv("DATABASE_URL"):
            return False
        database_url, direct_url = ProxyExtrasDBManager._engine_urls()
        try:
            return sql_migrations.repair_invalid_indexes(database_url, direct_url, lock_timeout)
        except (RuntimeError, OSError, ValueError) as exc:
            logger.warning(
                "Could not check for invalid indexes, will retry on the next database setup run. Error: %s",
                _redact_credentials(str(exc)),
            )
            return False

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
        database_url, direct_url = ProxyExtrasDBManager._engine_urls()
        try:
            return sql_migrations.apply_replica_identity_full(database_url, direct_url)
        except (RuntimeError, OSError, ValueError) as exc:
            logger.error(
                "Failed to set REPLICA IDENTITY FULL. Check the migration user's table ownership and database "
                "connection. %s",
                _redact_credentials(str(exc)),
            )
            return False

    @staticmethod
    def _setup(*, build_indexes: bool) -> bool:
        database_url, direct_url = ProxyExtrasDBManager._engine_urls()
        return sql_migrations.setup(
            database_url,
            direct_url,
            Path(ProxyExtrasDBManager._get_prisma_dir()) / "migrations",
            replica_identity=str_to_bool(os.getenv(REPLICA_IDENTITY_FULL_ENV_VAR)),
            build_indexes=build_indexes,
        )

    @staticmethod
    def setup_database() -> bool:
        """Run the whole startup migration in the Rust engine: warn when a newer build migrated the database, create
        a missing database, apply the packaged SQL migrations with retries and recovery, repair indexes an
        interrupted concurrent build left invalid, and re-assert REPLICA IDENTITY FULL when requested. Raises when
        the migrations could not be applied.

        The request-log indexes are not built here: the migration job builds them through
        `run_migration_job`, and a serving proxy that ran the migrations itself starts them through
        `start_request_log_index_build` once it is ready to serve."""
        return ProxyExtrasDBManager._setup(build_indexes=False)

    @staticmethod
    def migration_dry_run_summary() -> tuple[bool, str]:
        """`--check_migrations_against_existing_data`: the pending migrations applied for real on
        DIRECT_URL or DATABASE_URL inside one transaction that is rolled back, so Postgres reports
        what the upgrade would hit. (True, the per-migration timings) when they all apply,
        (False, Postgres's own error) when one does not."""
        if not os.environ.get("DATABASE_URL"):
            return (False, "DATABASE_URL is not set.")
        database_url, direct_url = ProxyExtrasDBManager._engine_urls()
        migrations_dir: Final = Path(ProxyExtrasDBManager._get_prisma_dir()) / "migrations"
        try:
            return sql_migrations.dry_run(database_url, migrations_dir, direct_url=direct_url)
        except sql_migrations.MigrationConnectionError as exc:
            return (False, f"Could not reach the database: {exc}")
        except (RuntimeError, OSError, ValueError) as exc:
            return (False, _redact_credentials(str(exc)))

    @staticmethod
    def build_request_log_indexes() -> bool:
        """Build the request-log indexes on the writer, in the schema the migrations target. Idempotent and never
        raises; False when an index is still missing or invalid, so the migration job reports it and gets rerun
        instead of leaving the table unindexed until the next deploy."""
        if not os.environ.get("DATABASE_URL"):
            return True
        database_url, direct_url = ProxyExtrasDBManager._engine_urls()
        try:
            return sql_migrations.build_request_log_indexes(database_url, direct_url)
        except (RuntimeError, OSError, ValueError) as exc:
            logger.warning(
                "Could not build the request-log indexes, leaving them for the next index build: %s",
                _redact_credentials(str(exc)),
            )
            return False

    @staticmethod
    def run_migration_job() -> bool:
        """The migration job's whole run: `setup_database`, then the request-log indexes, built synchronously so
        the job exits only once they are in place. False when an index could not be built, so the Job is rerun."""
        return ProxyExtrasDBManager._setup(build_indexes=True)

    @staticmethod
    def start_request_log_index_build(build: Callable[[], bool] = build_request_log_indexes) -> threading.Thread:
        """A serving proxy that ran the migrations itself (schema updates not disabled)
        builds the request-log indexes on a daemon thread, so a long build never delays
        readiness. A build that could not finish is logged and picked up by the next boot
        or the migration job."""
        thread: Final = threading.Thread(target=build, name="litellm-request-log-indexes", daemon=True)
        thread.start()
        return thread
