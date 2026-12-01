import hashlib
import multiprocessing
import os
import socket
import ssl
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final
from urllib.parse import quote, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
from litellm_proxy_extras import sql_migrations
from litellm_proxy_extras.migration_lock import PRISMA_ADVISORY_LOCK_KEY, MigrationConnectionError, migration_lock
from psycopg import sql

from tests.integration._support.client import eventually
from tests.integration._support.ports import allocate_port
from tests.integration._support.tls import server_context, write_self_signed_cert


def _url(base: str, *, user: str | None = None, password: str | None = None, **params: str) -> str:
    """`base` with its login replaced and `params` added, still a URL as Prisma and the engine require."""
    parts: Final = urlsplit(base)
    login: Final = (
        f"{quote(user)}:{quote(password or '')}@"
        if user
        else (parts.netloc.rpartition("@")[0] + "@" if "@" in parts.netloc else "")
    )
    query: Final = "&".join(filter(None, (parts.query, urlencode(params, quote_via=quote))))
    return urlunsplit(parts._replace(netloc=login + parts.netloc.rpartition("@")[2], query=query))


def _roll_back(url: str, name: str, started_at: str) -> None:
    """What an operator's `prisma migrate resolve --rolled-back` records for an unfinished attempt."""
    with psycopg.connect(url, autocommit=True) as db:
        db.execute(
            "UPDATE _prisma_migrations SET rolled_back_at = now() WHERE migration_name = %s "
            "AND started_at = %s::timestamptz AND finished_at IS NULL AND rolled_back_at IS NULL",
            (name, started_at),
        )


def _migration(directory: Path, name: str, script: str) -> Path:
    path: Final = directory / name / "migration.sql"
    path.parent.mkdir()
    path.write_text(script, encoding="utf-8")
    return path


def test_untrusted_postgres_certificate_reports_tls_failure_without_connection_credentials(tmp_path: Path) -> None:
    tls: Final = server_context(*write_self_signed_cert(tmp_path))
    password: Final = "migration-test-password"

    def handshake(listener: socket.socket) -> None:
        with listener.accept()[0] as client:
            assert client.recv(8, socket.MSG_WAITALL) == bytes.fromhex("0000000804d2162f")
            client.sendall(b"S")
            with pytest.raises(ssl.SSLError):
                tls.wrap_socket(client, server_side=True)

    port: Final = allocate_port()
    with socket.create_server(("127.0.0.1", port)) as listener, ThreadPoolExecutor(max_workers=1) as worker:
        listener.settimeout(10)
        negotiation: Final = worker.submit(handshake, listener)
        database: Final = f"postgresql://postgres:{password}@127.0.0.1:{port}/test"
        with pytest.raises(MigrationConnectionError, match=r"(?i)certificat") as failure:
            sql_migrations.deploy(f"{database}?sslmode=verify-full&sslrootcert=system", tmp_path, 10)
        negotiation.result(timeout=10)
    assert "P1001" not in str(failure.value)
    assert password not in str(failure.value)


def test_concurrent_deploys_apply_each_script_once_in_the_configured_schema(tmp_path: Path) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    schema: Final = 'tenant "one"'
    first: Final = _migration(tmp_path, "001_init", "CREATE TABLE events (value text);")
    second: Final = _migration(tmp_path, "002_insert", "INSERT INTO events VALUES ('a;b');")
    index: Final = _migration(tmp_path, "003_index", "CREATE INDEX CONCURRENTLY by_value ON events(value);")
    with ThreadPoolExecutor(max_workers=2) as workers:
        url: Final = f"{database_url}?schema={quote(schema)}"
        runs: Final = tuple(workers.submit(sql_migrations.deploy, url, tmp_path, 60) for _ in range(2))
        assert sorted(run.result() for run in runs) == [0, 3]

    with psycopg.connect(database_url) as connection:
        assert connection.execute("SELECT to_regclass('public.events')").fetchone() == (None,)
        connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        assert connection.execute("SELECT value FROM events").fetchall() == [("a;b",)]
        assert connection.execute(
            "SELECT indisvalid FROM pg_index WHERE indexrelid = 'by_value'::regclass"
        ).fetchone() == (True,)
        assert connection.execute(
            'SELECT migration_name, checksum, applied_steps_count FROM "_prisma_migrations" '
            "WHERE finished_at IS NOT NULL AND rolled_back_at IS NULL ORDER BY migration_name"
        ).fetchall() == [
            (path.parent.name, hashlib.sha256(path.read_bytes()).hexdigest(), 1) for path in (first, second, index)
        ]


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires a prefork worker")
def test_a_forked_worker_can_migrate_after_its_parent_finishes_startup(tmp_path: Path) -> None:
    url: Final = os.environ["DATABASE_URL"]
    _migration(tmp_path, "001_events", "CREATE TABLE events (id integer PRIMARY KEY)")
    assert sql_migrations.deploy(url, tmp_path, 20) == 1

    _migration(tmp_path, "002_write", "INSERT INTO events VALUES (42)")
    with multiprocessing.get_context("fork").Pool(1) as workers:
        result: Final = workers.apply_async(sql_migrations.deploy, (url, tmp_path, 20))
        assert result.get(timeout=30) == 1

    with psycopg.connect(url) as db:
        assert db.execute("SELECT id FROM events").fetchall() == [(42,)]
        assert sql_migrations.deploy(url, tmp_path, 20) == 0


def test_failed_migration_rolls_back_ddl_and_blocks_later_scripts_until_resolved(tmp_path: Path) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    _migration(tmp_path, "001_init", "CREATE TABLE journal (id integer);")
    failed: Final = _migration(tmp_path, "002_column", "ALTER TABLE journal ADD note text; SELECT 1 / 0;")
    _migration(tmp_path, "003_write", "INSERT INTO journal (id, note) VALUES (1, 'done');")

    with pytest.raises(sql_migrations.MigrationFailed, match="002_column"):
        sql_migrations.deploy(database_url, tmp_path, 60)

    with psycopg.connect(database_url) as connection:
        assert connection.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'journal' ORDER BY ordinal_position"
        ).fetchall() == [("id",)]
        assert connection.execute(
            'SELECT migration_name, finished_at IS NOT NULL, rolled_back_at IS NOT NULL FROM "_prisma_migrations" '
            "ORDER BY migration_name"
        ).fetchall() == [("001_init", True, False), ("002_column", False, False)]

    failed.write_text("ALTER TABLE journal ADD note text;", encoding="utf-8")
    non_utc: Final = _url(database_url, options="-cTimeZone=Asia/Seoul")
    with pytest.raises(sql_migrations.UnfinishedMigration, match="002_column") as unfinished:
        sql_migrations.deploy(non_utc, tmp_path, 60)
    started_at: Final = unfinished.value.started_at
    assert datetime.fromisoformat(started_at).utcoffset() == timedelta(0)
    _roll_back(non_utc, "002_column", started_at)
    assert sql_migrations.deploy(database_url, tmp_path, 60) == 2
    with psycopg.connect(database_url) as connection:
        assert connection.execute("SELECT * FROM journal").fetchall() == [(1, "done")]


def test_deploy_timeout_cancels_the_migration_and_allows_an_operator_to_retry(tmp_path: Path) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    blocked: Final = _migration(tmp_path, "001_slow", "CREATE TABLE journal (id int); SELECT pg_sleep(60);")
    with pytest.raises((sql_migrations.MigrationFailed, TimeoutError)):
        sql_migrations.deploy(database_url, tmp_path, 1)
    with psycopg.connect(database_url) as connection:
        assert connection.execute("SELECT to_regclass('journal')").fetchone() == (None,)
    blocked.write_text("CREATE TABLE journal (id int);", encoding="utf-8")
    assert sql_migrations.deploy(database_url, tmp_path, 60) == 1


def test_legacy_resolver_records_a_baseline_only_after_all_schema_changes_succeed(tmp_path: Path) -> None:
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    database_url: Final = os.environ["DATABASE_URL"]
    migrations: Final = tmp_path / "migrations"
    migrations.mkdir()
    _migration(migrations, "001_journal", "CREATE TABLE journal (id integer PRIMARY KEY, note text NOT NULL);")
    schema: Final = tmp_path / "schema.prisma"
    schema.write_text(
        'datasource db {\n  provider = "postgresql"\n  url = env("DATABASE_URL")\n}\n'
        "model journal {\n  id Int @id\n  note String\n}\n",
        encoding="utf-8",
    )
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute("CREATE TABLE journal (id integer PRIMARY KEY)")
        connection.execute("INSERT INTO journal VALUES (1)")
        with pytest.raises(RuntimeError, match="null"):
            ProxyExtrasDBManager._resolve_all_migrations(str(tmp_path), str(schema))
        assert connection.execute("SELECT to_regclass('_prisma_migrations')").fetchone() == (None,)
        assert connection.execute("SELECT * FROM journal").fetchall() == [(1,)]

        connection.execute("DELETE FROM journal")
        ProxyExtrasDBManager._resolve_all_migrations(str(tmp_path), str(schema))
        connection.execute("INSERT INTO journal VALUES (1, 'migrated')")
        assert connection.execute("SELECT * FROM journal").fetchall() == [(1, "migrated")]
        assert connection.execute(
            "SELECT migration_name FROM _prisma_migrations WHERE finished_at IS NOT NULL AND rolled_back_at IS NULL"
        ).fetchall() == [("001_journal",)]


@pytest.mark.parametrize(
    "previous_logs", ("ERROR: deadlock detected", "ERROR: canceling statement due to lock timeout")
)
def test_resolver_retries_an_unfinished_prisma_lock_failure(tmp_path: Path, previous_logs: str) -> None:
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    database_url: Final = os.environ["DATABASE_URL"]
    migrations: Final = tmp_path / "migrations"
    migrations.mkdir()
    _migration(migrations, "001_init", "CREATE TABLE events (value text);")
    assert sql_migrations.deploy(database_url, migrations, 60) == 1
    script: Final = _migration(migrations, "002_write", "INSERT INTO events VALUES ('recovered');")
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(
            "INSERT INTO _prisma_migrations (id, migration_name, checksum, logs) "
            "VALUES ('failed', '002_write', %s, %s)",
            (hashlib.sha256(script.read_bytes()).hexdigest(), previous_logs),
        )
        assert ProxyExtrasDBManager._run_database_v2(True, directory=str(tmp_path))
        assert connection.execute("SELECT * FROM events").fetchall() == [("recovered",)]
        assert connection.execute(
            "SELECT finished_at IS NOT NULL, rolled_back_at IS NOT NULL FROM _prisma_migrations "
            "WHERE migration_name = '002_write' ORDER BY started_at"
        ).fetchall() == [(False, True), (True, False)]


def test_backport_with_a_repeated_timestamp_keeps_existing_history(tmp_path: Path) -> None:
    url: Final = os.environ["DATABASE_URL"]
    current: Final = _migration(tmp_path, "001_current", "CREATE TABLE events (id int PRIMARY KEY);")
    assert sql_migrations.deploy(url, tmp_path, 30) == 1
    with psycopg.connect(url, autocommit=True) as db:
        first: Final = db.execute("SELECT id, checksum FROM _prisma_migrations").fetchone()
        _migration(tmp_path, "001_backport", "INSERT INTO events VALUES (1);")
        assert sql_migrations.deploy(url, tmp_path, 30) == 1
        assert sql_migrations.deploy(url, tmp_path, 30) == 0
        assert db.execute("SELECT id FROM events").fetchall() == [(1,)]
        assert (
            db.execute(
                "SELECT id, checksum FROM _prisma_migrations WHERE migration_name = %s", (current.parent.name,)
            ).fetchone()
            == first
        )


def test_upgrade_recognizes_released_sql_for_a_migration_with_spaces_in_its_name(tmp_path: Path) -> None:
    url: Final = os.environ["DATABASE_URL"]
    name: Final = "20251122125322_Add organization_id to spend logs"
    _migration(tmp_path, "001_init", 'CREATE TABLE "LiteLLM_SpendLogs" (id int PRIMARY KEY);')
    script: Final = _migration(
        tmp_path, name, '-- AlterTable\nALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN     "organization_id" TEXT;\n\n'
    )
    assert sql_migrations.deploy(url, tmp_path, 30) == 2
    with psycopg.connect(url, autocommit=True) as db:
        db.execute('INSERT INTO "LiteLLM_SpendLogs" VALUES (1, %s)', ("original",))
        recorded: Final = db.execute("SELECT * FROM _prisma_migrations ORDER BY id").fetchall()
        packaged: Final = Path(sql_migrations.__file__).with_name("migrations") / name / "migration.sql"
        script.write_bytes(packaged.read_bytes())
        assert sql_migrations.deploy(url, tmp_path, 30) == 0
        assert db.execute("SELECT * FROM _prisma_migrations ORDER BY id").fetchall() == recorded
        assert db.execute('SELECT organization_id FROM "LiteLLM_SpendLogs"').fetchall() == [("original",)]


def test_unrecognized_edit_to_a_finished_migration_blocks_pending_sql(tmp_path: Path) -> None:
    url: Final = os.environ["DATABASE_URL"]
    applied: Final = _migration(tmp_path, "002_create", "CREATE TABLE events (value int);\n")
    assert sql_migrations.deploy(url, tmp_path, 30) == 1
    with psycopg.connect(url, autocommit=True) as db:
        recorded: Final = db.execute("SELECT * FROM _prisma_migrations").fetchall()
        applied.write_bytes(applied.read_bytes().replace(b"\n", b"\r\n"))
        assert sql_migrations.deploy(url, tmp_path, 30) == 0
        applied.write_text("CREATE TABLE events (value text);", encoding="utf-8")
        _migration(tmp_path, "001_backport", "INSERT INTO events VALUES (42);")
        with pytest.raises(RuntimeError, match=r"002_create.*checksum"):
            sql_migrations.deploy(url, tmp_path, 30)
        assert db.execute("SELECT * FROM _prisma_migrations").fetchall() == recorded
        assert db.execute("SELECT * FROM events").fetchall() == []


def test_first_deploy_preserves_existing_views(tmp_path: Path) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    _migration(tmp_path, "001_note", "CREATE TABLE note AS SELECT message FROM previous_status;")
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute("CREATE VIEW previous_status AS SELECT 'upgrading' AS message")
        assert sql_migrations.deploy(database_url, tmp_path, 60) == 1
        assert connection.execute("SELECT message FROM note").fetchall() == [("upgrading",)]


def test_first_deploy_requires_a_baseline_before_changing_existing_tables(tmp_path: Path) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    _migration(tmp_path, "001_reset", "TRUNCATE note")
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute("CREATE TABLE note AS SELECT 'keep' AS message")
        with pytest.raises(sql_migrations.ExistingSchema):
            sql_migrations.deploy(database_url, tmp_path, 60)
        assert connection.execute("SELECT message FROM note").fetchall() == [("keep",)]
        assert connection.execute("SELECT to_regclass('_prisma_migrations')").fetchone() == (None,)


@pytest.mark.parametrize("use_v2_resolver", (False, True), ids=("legacy", "v2"))
def test_restart_retries_once_when_the_writer_dies_during_transactional_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_v2_resolver: bool
) -> None:
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    database_url: Final = os.environ["DATABASE_URL"]
    monkeypatch.setenv("LITELLM_MIGRATION_DIR", str(tmp_path))
    assert ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=True)
    name: Final = "99999999999999_receipt"
    _migration(tmp_path / "migrations", name, """INSERT INTO "LiteLLM_Config" (param_name) VALUES ('receipt');""")
    receipt: Final = """SELECT count(*) FROM "LiteLLM_Config" WHERE param_name = 'receipt'"""
    history: Final = (
        "SELECT id, applied_steps_count, finished_at IS NOT NULL FROM _prisma_migrations WHERE migration_name = %s"
    )
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(
            "CREATE SEQUENCE finish_attempts; "
            "CREATE FUNCTION interrupt_finish() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
            "IF nextval('finish_attempts') > 1 THEN RETURN NEW; END IF; "
            "PERFORM pg_terminate_backend(pg_backend_pid()); RETURN NEW; END $$; "
            "CREATE TRIGGER interrupt_finish BEFORE UPDATE ON _prisma_migrations FOR EACH ROW "
            "WHEN (NEW.finished_at IS NOT NULL) EXECUTE FUNCTION interrupt_finish()"
        )
        with pytest.raises(RuntimeError):
            ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=True)
        assert connection.execute(receipt).fetchone() == (0,)
        (interrupted,) = connection.execute(history, (name,)).fetchall()
        assert interrupted[1:] == (0, False)

        connection.execute("DROP TRIGGER interrupt_finish ON _prisma_migrations")
        assert ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=use_v2_resolver)
        assert connection.execute(
            "SELECT applied_steps_count, finished_at IS NOT NULL, rolled_back_at IS NOT NULL "
            "FROM _prisma_migrations WHERE migration_name = %s ORDER BY started_at",
            (name,),
        ).fetchall() == [(0, False, True), (1, True, False)]
        assert connection.execute(receipt).fetchone() == (1,)


def test_recovery_cannot_replay_sql_while_a_writer_that_lost_its_lock_is_still_running(tmp_path: Path) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    retry_url: Final = _url(database_url, application_name="retrying_migration")
    _migration(tmp_path, "001_init", "CREATE TABLE events (value int);")
    assert sql_migrations.deploy(database_url, tmp_path, 30) == 1
    name: Final = "002_write"
    _migration(tmp_path, name, "SELECT pg_advisory_xact_lock(812321); INSERT INTO events VALUES (7);")

    def recover(started_at: str) -> int:
        _roll_back(retry_url, name, started_at)
        return sql_migrations.deploy(retry_url, tmp_path, 30)

    with psycopg.connect(database_url, autocommit=True) as admin, ThreadPoolExecutor(max_workers=2) as workers:
        admin.execute("SELECT pg_advisory_lock(812321)")
        owner: Final = workers.submit(sql_migrations.deploy, database_url, tmp_path, 30)
        try:
            eventually(
                lambda: admin.execute(
                    "SELECT 1 FROM pg_locks WHERE database = "
                    "(SELECT oid FROM pg_database WHERE datname = current_database()) "
                    "AND locktype = 'advisory' AND objid = 812321 AND NOT granted"
                ).fetchone(),
                bool,
            )
            started: Final = admin.execute(
                "SELECT started_at::text FROM _prisma_migrations WHERE migration_name = %s", (name,)
            ).fetchone()
            assert admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_locks WHERE locktype = 'advisory' AND objid = %s "
                "AND database = (SELECT oid FROM pg_database WHERE datname = current_database()) AND granted",
                (PRISMA_ADVISORY_LOCK_KEY,),
            ).fetchall() == [(True,)]
            assert started is not None and isinstance(started[0], str)
            retry: Final = workers.submit(recover, started[0])
            eventually(
                lambda: (
                    owner.done()
                    or bool(
                        admin.execute(
                            "SELECT 1 FROM pg_stat_activity WHERE datname = current_database() "
                            "AND application_name = 'retrying_migration' AND wait_event_type = 'Lock'"
                        ).fetchone()
                    )
                ),
                bool,
            )
        finally:
            admin.execute("SELECT pg_advisory_unlock(812321)")
        with pytest.raises(RuntimeError):
            owner.result()
        assert retry.result() == 1
        assert admin.execute("SELECT value FROM events").fetchall() == [(7,)]
        assert admin.execute(
            "SELECT rolled_back_at IS NOT NULL, finished_at IS NOT NULL FROM _prisma_migrations "
            "WHERE migration_name = %s ORDER BY started_at",
            (name,),
        ).fetchall() == [(True, False), (False, True)]


@pytest.mark.parametrize(
    ("options", "timeout", "custom_index"),
    (
        pytest.param("-cstatement_timeout=1000", 30, False, id="server_timeout"),
        pytest.param("", 1, False, id="deploy_timeout"),
        pytest.param("-ctrack_activities=off", 1, False, id="hidden_activity"),
        pytest.param("-cstatement_timeout=1000", 30, True, id="custom_index"),
    ),
)
def test_interrupted_packaged_index_build_can_retry_and_repair_the_index(
    tmp_path: Path, options: str, timeout: int, custom_index: bool
) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    name: Final = "20261008000100_lens_due_at_index"
    packaged: Final = Path(sql_migrations.__file__).with_name("migrations") / name / "migration.sql"
    source: Final = packaged.read_text(encoding="utf-8")
    _migration(tmp_path, "001_init", 'CREATE TABLE "LiteLLM_Lens" (due_at timestamptz)')
    assert sql_migrations.deploy(database_url, tmp_path, 30) == 1
    _migration(tmp_path, name, source.replace('"due_at"', '"due_at" DESC') if custom_index else source)
    url: Final = _url(database_url, options=options) if options else database_url
    with psycopg.connect(database_url) as reader:
        reader.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        reader.execute('SELECT * FROM "LiteLLM_Lens"')
        with pytest.raises((TimeoutError, sql_migrations.MigrationFailed)):
            sql_migrations.deploy(url, tmp_path, timeout)

    with psycopg.connect(database_url, autocommit=True) as admin:

        def valid_index() -> bool:
            return admin.execute(
                """SELECT indisvalid FROM pg_index WHERE indexrelid = '"LiteLLM_Lens_due_at_idx"'::regclass"""
            ).fetchone() == (True,)

        assert not valid_index()
        if custom_index:
            with pytest.raises(sql_migrations.UnfinishedMigration, match=name):
                sql_migrations.deploy(database_url, tmp_path, 30)
            return
        assert sql_migrations.deploy(database_url, tmp_path, 30) == 1
        assert valid_index()
        assert admin.execute(
            "SELECT rolled_back_at IS NOT NULL, finished_at IS NOT NULL FROM _prisma_migrations "
            "WHERE migration_name = %s ORDER BY started_at",
            (name,),
        ).fetchall() == [(True, False), (False, True)]


def test_suppressed_completion_rolls_back_the_schema_change(tmp_path: Path) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    assert sql_migrations.deploy(database_url, tmp_path, 30) == 0
    _migration(tmp_path, "001_receipt", "CREATE TABLE receipt (id int)")
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute("CREATE FUNCTION skip_update() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END $$")
        admin.execute(
            "CREATE TRIGGER hold_history BEFORE UPDATE ON _prisma_migrations "
            "FOR EACH ROW WHEN (NEW.finished_at IS NOT NULL) EXECUTE FUNCTION skip_update()"
        )
        with pytest.raises(RuntimeError, match="migration history"):
            sql_migrations.deploy(database_url, tmp_path, 30)
        assert admin.execute("SELECT applied_steps_count, finished_at FROM _prisma_migrations").fetchall() == [
            (0, None)
        ]
        assert admin.execute("SELECT to_regclass('receipt') IS NOT NULL").fetchone() == (False,)


@contextmanager
def _two_connection_writer(database_url: str) -> Iterator[tuple[str, str]]:
    role: Final = f"migration_{uuid4().hex}"
    password: Final = uuid4().hex
    identifier: Final = sql.Identifier(role)
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN CONNECTION LIMIT 2 PASSWORD {}").format(identifier, sql.Literal(password))
        )
        try:
            admin.execute(sql.SQL("CREATE SCHEMA {} AUTHORIZATION {}").format(identifier, identifier))
            yield _url(database_url, user=role, password=password), role
        finally:
            admin.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(identifier))
            admin.execute(sql.SQL("DROP ROLE {}").format(identifier))


def test_concurrent_index_build_observes_new_history_under_repeatable_read(tmp_path: Path) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    url: Final = _url(database_url, options=r"-cdefault_transaction_isolation=repeatable\ read")
    _migration(tmp_path, "001_init", "CREATE TABLE events (id int)")
    _migration(tmp_path, "002_index", "CREATE INDEX CONCURRENTLY by_event ON events (id)")
    with migration_lock(url):
        assert sql_migrations.deploy(url, tmp_path, 5) == 2
    with psycopg.connect(database_url) as connection:
        assert connection.execute(
            "SELECT indisvalid FROM pg_index WHERE indexrelid = 'by_event'::regclass"
        ).fetchone() == (True,)


def test_concurrent_index_build_uses_at_most_two_database_connections(tmp_path: Path) -> None:
    _migration(tmp_path, "001_init", "CREATE TABLE events (id int)")
    _migration(tmp_path, "002_index", "CREATE INDEX CONCURRENTLY events_id ON events (id)")
    with _two_connection_writer(os.environ["DATABASE_URL"]) as (url, schema):
        assert sql_migrations.deploy(_url(url, schema=schema), tmp_path, 30) == 2
        with psycopg.connect(url) as connection:
            assert connection.execute(
                "SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass(%s)", (f"{schema}.events_id",)
            ).fetchone() == (True,)


def test_hidden_migration_history_cannot_trigger_baselining_or_replay(tmp_path: Path) -> None:
    _migration(tmp_path, "001_init", "CREATE TABLE events (id int)")
    with _two_connection_writer(os.environ["DATABASE_URL"]) as (url, schema):
        assert sql_migrations.deploy(_url(url, schema=schema), tmp_path, 30) == 1
        with psycopg.connect(url, autocommit=True) as connection:
            ledger: Final = sql.Identifier(schema, "_prisma_migrations")
            connection.execute(sql.SQL("ALTER TABLE {} ENABLE ROW LEVEL SECURITY").format(ledger))
            connection.execute(sql.SQL("ALTER TABLE {} FORCE ROW LEVEL SECURITY").format(ledger))
            with pytest.raises(psycopg.errors.InsufficientPrivilege, match="row-level security"):
                sql_migrations.schema_needs_baseline(connection, schema)
        with pytest.raises(RuntimeError, match="row-level security"):
            sql_migrations.deploy(_url(url, schema=schema), tmp_path, 30)


@pytest.mark.parametrize("empty_ledger", (True, False))
def test_partitioned_table_without_history_requires_a_baseline(tmp_path: Path, empty_ledger: bool) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    _migration(tmp_path, "001_drop", "DROP TABLE existing_events")
    with psycopg.connect(database_url, autocommit=True) as admin:
        if empty_ledger:
            sql_migrations.create_ledger(admin, "public")
        admin.execute("CREATE TABLE existing_events (id int) PARTITION BY RANGE (id)")
        assert sql_migrations.schema_needs_baseline(admin, "public")
        with pytest.raises(sql_migrations.ExistingSchema):
            sql_migrations.deploy(database_url, tmp_path, 30)
        assert admin.execute("SELECT to_regclass('existing_events') IS NOT NULL").fetchone() == (True,)


@pytest.mark.parametrize("target", ("other(id)", '"LiteLLM_Lens"(other_date)', '"LiteLLM_Lens"(due_at) WHERE false'))
def test_existing_index_with_the_wrong_definition_cannot_satisfy_a_packaged_migration(
    tmp_path: Path, target: str
) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    name: Final = "20261008000100_lens_due_at_index"
    source: Final = Path(sql_migrations.__file__).with_name("migrations") / name / "migration.sql"
    _migration(
        tmp_path,
        "001_init",
        'CREATE TABLE "LiteLLM_Lens" (due_at timestamptz, other_date timestamptz); CREATE TABLE other (id int); '
        f'CREATE INDEX "LiteLLM_Lens_due_at_idx" ON {target}',
    )
    _migration(tmp_path, name, source.read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError, match="did not create index"):
        sql_migrations.deploy(database_url, tmp_path, 30)
    with psycopg.connect(database_url) as admin:
        assert admin.execute(
            "SELECT finished_at FROM _prisma_migrations WHERE migration_name = %s", (name,)
        ).fetchall() == [(None,)]


@pytest.mark.parametrize("initial_sql", ("", "ROLLBACK; "))
def test_an_explicit_partial_commit_preserves_the_failure_and_cannot_be_automatically_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, initial_sql: str
) -> None:
    url: Final = os.environ["DATABASE_URL"]
    monkeypatch.setenv("DIRECT_URL", "postgresql://writer:example-diagnostic-secret@localhost/unused")
    _migration(tmp_path, "001_init", "CREATE TABLE receipts (value int)")
    _migration(
        tmp_path,
        "002_partial",
        initial_sql + "INSERT INTO receipts VALUES (123); COMMIT; "
        "DO $$ BEGIN RAISE EXCEPTION 'failure after commit: example-diagnostic-secret; deadlock detected'; END $$;",
    )
    with pytest.raises(sql_migrations.MigrationFailed):
        sql_migrations.deploy(url, tmp_path, 30)
    with pytest.raises(sql_migrations.UnfinishedMigration, match="failure after commit") as unresolved:
        sql_migrations.deploy(url, tmp_path, 30)
    assert "example-diagnostic-secret" not in unresolved.value.logs
    with psycopg.connect(url) as db:
        assert db.execute("SELECT value FROM receipts").fetchall() == [(123,)]
