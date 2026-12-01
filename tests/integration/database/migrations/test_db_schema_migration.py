import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import pytest
from litellm_proxy_extras import sql_migrations
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout

from litellm.rust_bridge._native import migration_request_log_indexes

_CREATE_INDEX_STATEMENT: Final = re.compile(
    r'^\s*CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?"(?P<index>[^"]+)"\s+ON\b',
    re.IGNORECASE,
)
_DROP_INDEX_STATEMENT: Final = re.compile(
    r'^\s*DROP\s+INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+EXISTS\s+)?(?:"[^"]+"\.)?"(?P<index>[^"]+)"\s*(?:CASCADE|RESTRICT)?\s*$',
    re.IGNORECASE,
)


def _filter_request_log_index_diff(diff_sql: str) -> str:
    """Remove creates of the indexes the migration job builds, and drops of the partial ones Prisma cannot declare."""
    indexes: Final = migration_request_log_indexes()
    names: Final = frozenset(name for _, name, _, _ in indexes)
    partial_names: Final = frozenset(name for _, name, _, partial in indexes if partial)
    kept: Final = tuple(
        statement for statement in diff_sql.split(";") if not _changes_owned_index(statement, names, partial_names)
    )
    return ";".join(kept) if any(part.strip() for part in kept) else ""


def _changes_owned_index(statement: str, names: frozenset[str], partial_names: frozenset[str]) -> bool:
    sql: Final = "\n".join(line for line in statement.splitlines() if not line.lstrip().startswith("--"))
    create: Final = _CREATE_INDEX_STATEMENT.match(sql)
    drop: Final = _DROP_INDEX_STATEMENT.match(sql)
    return (create is not None and create["index"] in names) or (drop is not None and drop["index"] in partial_names)


@pytest.mark.parametrize(
    ("diff", "drift"),
    (
        ('CREATE INDEX "LiteLLM_SpendLogs_litellm_call_id_idx" ON "LiteLLM_SpendLogs"("litellm_call_id");\n', ""),
        ('DROP INDEX IF EXISTS "LiteLLM_EndUserTable_restricted_idx";', ""),
        (
            'ALTER TABLE "LiteLLM_BudgetTable" ADD COLUMN "updated_by" TEXT;'
            'CREATE INDEX "LiteLLM_SpendLogs_session_id_idx" ON "LiteLLM_SpendLogs"("session_id");',
            'ALTER TABLE "LiteLLM_BudgetTable" ADD COLUMN "updated_by" TEXT;',
        ),
        ('DROP INDEX "LiteLLM_SpendLogs_litellm_call_id_idx";', 'DROP INDEX "LiteLLM_SpendLogs_litellm_call_id_idx";'),
        ('CREATE INDEX "LiteLLM_SpendLogs_end_user_idx" ON "LiteLLM_SpendLogs"("end_user");', None),
    ),
    ids=("job-index-create", "partial-index-drop", "other-drift-kept", "job-index-drop-kept", "other-index-kept"),
)
def test_only_the_migration_job_indexes_are_filtered_from_the_schema_diff(diff: str, drift: str | None) -> None:
    assert _filter_request_log_index_diff(diff) == (diff if drift is None else drift)


@pytest.mark.skipif(
    "DATABASE_URL" not in os.environ,
    reason="requires a postgres database (DATABASE_URL)",
)
def test_schema_migration_in_sync():
    """Fail if schema.prisma has changes not captured by the committed migrations.

    Applies every committed migration to an empty database, then diffs the result
    against schema.prisma. A non-empty diff means the schema was changed without a
    matching migration being generated. The request-log indexes the migration job
    builds are declared in the schema and deliberately absent from the migrations,
    so those statements are filtered out before the diff is judged.
    """
    db_url: Final = os.environ["DATABASE_URL"]
    migrations: Final = Path("litellm/proxy-extras/litellm_proxy_extras/migrations")
    schema_path: Final = Path("litellm/schema.prisma")
    assert sql_migrations.deploy(db_url, migrations, prisma_migrate_deploy_timeout()) > 0

    diff = subprocess.run(
        [
            "prisma",
            "migrate",
            "diff",
            "--from-url",
            db_url,
            "--to-schema-datamodel",
            str(schema_path),
            "--script",
            "--exit-code",
        ],
        capture_output=True,
        text=True,
    )

    if diff.returncode == 2:
        drift = _filter_request_log_index_diff(diff.stdout)
        if drift.strip():
            pytest.fail(
                "Schema changes detected that no migration captures. Run "
                "`python litellm/scripts/ci_cd/run_migration.py <migration_name>`.\n\n" + drift
            )
    else:
        assert diff.returncode == 0, f"prisma migrate diff errored: {diff.stderr}"


def _migration(history: Path, name: str, script: str) -> Path:
    folder: Final = history / "migrations" / name
    folder.mkdir(parents=True)
    (folder / "migration.sql").write_text(script, encoding="utf-8")
    return folder


def _journal_history(directory: Path) -> None:
    schema: Final = 'datasource db {\n provider = "postgresql"\n url = env("DATABASE_URL")\n}\n'
    (directory / "schema.prisma").write_text(schema + "model journal {\n id Int @id\n}\n", encoding="utf-8")
    _migration(directory, "001_init", "CREATE TABLE journal(id integer PRIMARY KEY);")
    sql_migrations.deploy(os.environ["DATABASE_URL"], directory / "migrations", 60)


def test_duplicate_object_does_not_mark_later_statements_applied(tmp_path: Path) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    _journal_history(tmp_path)
    _migration(tmp_path, "002_insert", "CREATE TABLE journal(id integer PRIMARY KEY); INSERT INTO journal VALUES (5)")
    with pytest.raises(sql_migrations.MigrationFailed, match="002_insert"):
        ProxyExtrasDBManager._deploy_sql_migrations(str(tmp_path))
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        assert connection.execute("SELECT id FROM journal").fetchall() == []
        assert connection.execute(
            "SELECT finished_at, rolled_back_at FROM _prisma_migrations WHERE migration_name = '002_insert'"
        ).fetchall() == [(None, None)]


def test_tables_without_history_stop_startup_with_the_baseline_steps_and_change_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    _journal_history(tmp_path)
    monkeypatch.setenv("LITELLM_MIGRATION_DIR", str(tmp_path))
    _migration(tmp_path, "002_insert", "INSERT INTO journal VALUES (5)")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute("DROP TABLE _prisma_migrations")
        connection.execute("INSERT INTO journal VALUES (7)")
        with pytest.raises(RuntimeError) as refused:
            ProxyExtrasDBManager.setup_database()
        assert sql_migrations.baseline_required() in str(refused.value)
        assert connection.execute("SELECT id FROM journal").fetchall() == [(7,)]
        assert connection.execute("SELECT to_regclass('_prisma_migrations')").fetchone() == (None,)


def test_permission_denial_after_a_commit_preserves_the_unfinished_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    from tests.integration.database.test_migration_error_logging import owned_database

    admin: Final = urlsplit(os.environ["DATABASE_URL"])
    with owned_database("partial-test-role") as role_url:
        owner: Final = urlunsplit(admin._replace(path=urlsplit(role_url).path))
        with psycopg.connect(owner, autocommit=True) as connection, monkeypatch.context() as env:
            env.setenv("DATABASE_URL", role_url)
            _journal_history(tmp_path)
            connection.execute("CREATE TABLE restricted_table(id integer)")
            _migration(tmp_path, "002_partial", "INSERT INTO journal VALUES(5); COMMIT; DELETE FROM restricted_table;")
            with pytest.raises(RuntimeError, match="insufficient permissions"):
                ProxyExtrasDBManager._run_database_v2(str(tmp_path))
            with pytest.raises(RuntimeError, match="could not be verified"):
                ProxyExtrasDBManager._run_database_v2(str(tmp_path))
            assert connection.execute("SELECT id FROM journal").fetchall() == [(5,)]
            assert connection.execute(
                "SELECT finished_at, rolled_back_at FROM _prisma_migrations WHERE migration_name = '002_partial'"
            ).fetchall() == [(None, None)]


@pytest.mark.parametrize("replacement", (None, "SELECT 1;"), ids=("original", "inert-replacement"))
def test_a_prisma_lock_failure_after_a_commit_is_never_replayed_or_skipped(
    tmp_path: Path, replacement: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    _journal_history(tmp_path)
    monkeypatch.setenv("LITELLM_MIGRATION_DIR", str(tmp_path))
    script: Final = "INSERT INTO journal VALUES(5); COMMIT; INSERT INTO journal VALUES(6);"
    _migration(tmp_path, "002_partial", replacement if replacement else script)
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute("INSERT INTO journal VALUES(5)")
        connection.execute(
            "INSERT INTO _prisma_migrations(id, migration_name, checksum, logs) VALUES "
            "('partial', '002_partial', %s, 'ERROR: deadlock detected')",
            (hashlib.sha256(script.encode()).hexdigest(),),
        )
        with pytest.raises(RuntimeError, match="could not be verified"):
            ProxyExtrasDBManager.setup_database()
        assert connection.execute("SELECT id FROM journal").fetchall() == [(5,)]
        assert connection.execute(
            "SELECT id, finished_at, rolled_back_at FROM _prisma_migrations WHERE migration_name = '002_partial'"
        ).fetchall() == [("partial", None, None)]
