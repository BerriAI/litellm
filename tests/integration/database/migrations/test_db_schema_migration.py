import hashlib
import os
import subprocess
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import pytest
from litellm_proxy_extras import sql_migrations
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout
from litellm_proxy_extras.request_log_indexes import filter_request_log_index_diff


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
        drift = filter_request_log_index_diff(diff.stdout)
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


def test_legacy_reconciliation_preserves_newer_schema_when_applying_a_backport(tmp_path: Path) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    database_url: Final = os.environ["DATABASE_URL"]
    _journal_history(tmp_path)
    future: Final = _migration(
        tmp_path, "003_future", "CREATE TABLE receipts(id integer PRIMARY KEY); INSERT INTO receipts VALUES (17)"
    )
    sql_migrations.deploy(database_url, tmp_path / "migrations", 60)
    future.rename(tmp_path / future.name)
    _migration(tmp_path, "002_backport", "INSERT INTO journal VALUES (5)")
    assert ProxyExtrasDBManager._legacy_deploy(str(tmp_path))
    with psycopg.connect(database_url) as connection:
        assert connection.execute("SELECT id FROM journal").fetchall() == [(5,)]
        assert connection.execute("SELECT id FROM receipts").fetchall() == [(17,)]


def test_duplicate_object_does_not_mark_later_statements_applied(tmp_path: Path) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    _journal_history(tmp_path)
    _migration(tmp_path, "002_insert", "CREATE TABLE journal(id integer PRIMARY KEY); INSERT INTO journal VALUES (5)")
    with pytest.raises(sql_migrations.MigrationFailed, match="002_insert"):
        ProxyExtrasDBManager._legacy_deploy(str(tmp_path))
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        assert connection.execute("SELECT id FROM journal").fetchall() == []
        assert connection.execute(
            "SELECT finished_at, rolled_back_at FROM _prisma_migrations WHERE migration_name = '002_insert'"
        ).fetchall() == [(None, None)]


def test_legacy_adoption_keeps_its_database_snapshot_out_of_the_next_installation(tmp_path: Path) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    from tests.integration._support.database import scratch_database

    _journal_history(tmp_path)
    database_url: Final = os.environ["DATABASE_URL"]
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute("TRUNCATE _prisma_migrations")
        connection.execute("INSERT INTO journal VALUES (7)")
        assert not ProxyExtrasDBManager._legacy_deploy(str(tmp_path))
        assert ProxyExtrasDBManager._legacy_deploy(str(tmp_path))
        assert connection.execute("SELECT id FROM journal").fetchall() == [(7,)]
        history: Final = connection.execute(
            "SELECT migration_name FROM _prisma_migrations WHERE finished_at IS NOT NULL"
        ).fetchall()
        assert set(history) == {("001_init",), ("0_init",)}
    with scratch_database() as fresh, psycopg.connect(fresh) as connection:
        sql_migrations.deploy(fresh, tmp_path / "migrations", 60)
        assert connection.execute("SELECT id FROM journal").fetchall() == []
        assert connection.execute("SELECT migration_name FROM _prisma_migrations").fetchall() == [("001_init",)]


def test_dry_run_rejects_an_internal_commit_without_persisting_ddl(tmp_path: Path) -> None:
    import psycopg
    from litellm_proxy_extras.migration_dry_run import dry_run

    _migration(tmp_path, "001_work", "CREATE TABLE unexpected_commit(id integer); COMMIT;")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        result: Final = dry_run(connection, "public", tmp_path / "migrations")
        assert result.rejected is not None and result.rejected.name == "001_work"
        assert connection.execute("SELECT to_regclass('unexpected_commit')").fetchone() == (None,)


def test_dry_run_checks_the_configured_schema_and_can_simulate_creating_it(tmp_path: Path) -> None:
    import psycopg
    from litellm_proxy_extras.migration_dry_run import dry_run

    _migration(tmp_path, "001_work", "CREATE TABLE journal(id integer);")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute("CREATE TABLE outside_the_migration(id integer)")
        refused: Final = dry_run(
            connection, "public", tmp_path / "migrations", baseline_check=lambda: "schema mismatch"
        )
        assert refused.baseline is not None and refused.baseline.refusal == "schema mismatch"
        fresh: Final = dry_run(
            connection, "future schema", tmp_path / "migrations", baseline_check=lambda: "schema mismatch"
        )
        assert fresh.ok and tuple(entry.name for entry in fresh.applied) == ("001_work",)
        assert connection.execute("SELECT to_regnamespace('future schema')").fetchone() == (None,)


def test_permission_denial_after_a_commit_preserves_the_unfinished_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    from tests.integration.database.test_v1_migration_error_logging import owned_database

    admin: Final = urlsplit(os.environ["DATABASE_URL"])
    with owned_database("partial-test-role") as role_url:
        owner: Final = urlunsplit(admin._replace(path=urlsplit(role_url).path))
        with psycopg.connect(owner, autocommit=True) as connection, monkeypatch.context() as env:
            env.setenv("DATABASE_URL", role_url)
            _journal_history(tmp_path)
            connection.execute("CREATE TABLE restricted_table(id integer)")
            _migration(tmp_path, "002_partial", "INSERT INTO journal VALUES(5); COMMIT; DELETE FROM restricted_table;")
            with pytest.raises(RuntimeError, match="insufficient permissions"):
                ProxyExtrasDBManager._legacy_deploy(str(tmp_path))
            with pytest.raises(RuntimeError, match="cannot be verified"):
                ProxyExtrasDBManager._legacy_deploy(str(tmp_path))
            assert connection.execute("SELECT id FROM journal").fetchall() == [(5,)]
            assert connection.execute(
                "SELECT finished_at, rolled_back_at FROM _prisma_migrations WHERE migration_name = '002_partial'"
            ).fetchall() == [(None, None)]


def test_legacy_baseline_rolls_back_when_the_ledger_does_not_record_every_migration(tmp_path: Path) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    _journal_history(tmp_path)
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute("TRUNCATE _prisma_migrations")
        connection.execute(
            "CREATE FUNCTION skip_baseline() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END $$;"
            "CREATE TRIGGER skip_baseline BEFORE INSERT ON _prisma_migrations FOR EACH ROW "
            "WHEN (NEW.migration_name = '001_init') EXECUTE FUNCTION skip_baseline()"
        )
        with pytest.raises(RuntimeError, match="record every baseline migration"):
            ProxyExtrasDBManager._legacy_deploy(str(tmp_path))
        assert connection.execute("SELECT migration_name FROM _prisma_migrations").fetchall() == []


def test_a_generated_enum_reconciliation_commits_with_the_entire_legacy_baseline(tmp_path: Path) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    _migration(tmp_path, "001_initial", "SELECT 1;")
    schema: Final = tmp_path / "schema.prisma"
    schema.write_text(
        'datasource db {\n provider = "postgresql"\n url = env("DATABASE_URL")\n}\n'
        "enum status {\n first\n}\nmodel journal {\n id Int @id\n status status\n note String\n "
        'message String @default("BEGIN; COMMIT;")\n}\n',
        encoding="utf-8",
    )
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute(
            "CREATE TYPE status AS ENUM('first', 'second'); CREATE TABLE journal(id integer PRIMARY KEY, "
            "status status NOT NULL); INSERT INTO journal VALUES(1, 'first');"
        )
        with pytest.raises(RuntimeError, match="null"):
            ProxyExtrasDBManager._resolve_all_migrations(str(tmp_path), str(schema))
        assert connection.execute("SELECT enum_range(NULL::status)::text").fetchone() == ("{first,second}",)
        assert connection.execute("SELECT to_regclass('_prisma_migrations')").fetchone() == (None,)
        connection.execute("DELETE FROM journal")
        ProxyExtrasDBManager._resolve_all_migrations(str(tmp_path), str(schema))
        assert connection.execute("SELECT enum_range(NULL::status)::text").fetchone() == ("{first}",)
        assert connection.execute(
            "INSERT INTO journal(id, status, note) VALUES (2, 'first', 'ok') RETURNING message"
        ).fetchone() == ("BEGIN; COMMIT;",)


def test_v2_adopts_an_empty_ledger_only_in_the_verified_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    import psycopg
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    base: Final = os.environ["DATABASE_URL"]
    schema: Final = Path(sql_migrations.__file__).with_name("schema.prisma")
    separator: Final = "&" if urlsplit(base).query else "?"
    target: Final = f"{base}{separator}schema=migration_target"
    monkeypatch.setenv("DATABASE_URL", target)
    monkeypatch.setenv("DIRECT_URL", f"{base}{separator}schema=public")
    subprocess.run(
        ["prisma", "db", "push", "--skip-generate", "--schema", str(schema)], check=True, capture_output=True
    )
    with psycopg.connect(base, autocommit=True) as connection:
        sql_migrations.create_ledger(connection, "migration_target")
        connection.execute("CREATE TABLE migration_target.extra_table(id integer)")
        with pytest.raises(RuntimeError, match="Cannot automatically baseline"):
            ProxyExtrasDBManager._setup_database_v2(use_migrate=True)
        assert connection.execute("SELECT migration_name FROM migration_target._prisma_migrations").fetchall() == []
        connection.execute("DROP TABLE migration_target.extra_table")
        connection.execute("CREATE TABLE public.extra_table(id integer)")
        assert ProxyExtrasDBManager._setup_database_v2(use_migrate=True)
        expected: Final = {path.parent.name for path in schema.with_name("migrations").glob("*/migration.sql")}
        recorded: Final = connection.execute(
            "SELECT migration_name FROM migration_target._prisma_migrations "
            "WHERE finished_at IS NOT NULL AND applied_steps_count = 0"
        ).fetchall()
        assert {row[0] for row in recorded} == expected
        assert connection.execute("SELECT to_regclass('public._prisma_migrations')").fetchone() == (None,)


@pytest.mark.parametrize("v2", (False, True), ids=("legacy", "v2"))
@pytest.mark.parametrize("replacement", (None, "SELECT 1;"), ids=("original", "inert-replacement"))
def test_a_prisma_lock_failure_after_a_commit_is_never_replayed_or_skipped(
    tmp_path: Path, v2: bool, replacement: str | None, monkeypatch: pytest.MonkeyPatch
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
        with pytest.raises(RuntimeError, match=r"cannot be verified|could not be verified"):
            ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=v2)
        assert connection.execute("SELECT id FROM journal").fetchall() == [(5,)]
        assert connection.execute(
            "SELECT id, finished_at, rolled_back_at FROM _prisma_migrations WHERE migration_name = '002_partial'"
        ).fetchall() == [("partial", None, None)]
