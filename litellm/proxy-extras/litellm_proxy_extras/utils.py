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


class ProxyExtrasDBManager:
    @staticmethod
    def _get_prisma_dir() -> str:
        package: Final = Path(__file__).parent
        custom: Final = os.getenv("LITELLM_MIGRATION_DIR")
        if not custom:
            return str(package)
        target: Final = Path(custom)
        shutil.copytree(package / "migrations", target / "migrations", dirs_exist_ok=True)
        return str(target)

    @staticmethod
    def _engine_urls() -> tuple[str, str | None]:
        database_url: Final = os.environ.get("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is required for migrations")
        return database_url, os.environ.get("DIRECT_URL") or None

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
