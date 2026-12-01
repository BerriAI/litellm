import logging
import os
import time
from pathlib import Path
from typing import Final

import psycopg
import pytest
from pydantic import TypeAdapter

from litellm._logging import RUST_FIELDS_RECORD_ATTR
from litellm.rust_bridge import _native
from tests.integration._support.database import read_rows
from tests.integration._support.timing import assert_enforced_within
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

CANCEL_SLACK_SECONDS: Final = 15.0
FAILURE: Final = TypeAdapter(tuple[str, str, str | None, str | None, str | None, str | None, str | None])


def write(directory: Path, name: str, sql: str) -> None:
    (directory / name).mkdir(parents=True, exist_ok=True)
    (directory / name / "migration.sql").write_text(sql)


def deploy(directory: Path, *, url: str | None = None) -> int:
    return _native.migration_deploy(url or os.environ["DATABASE_URL"], None, str(directory))


def test_applies_migrations_once_and_records_the_prisma_history(tmp_path: Path) -> None:
    write(tmp_path, "020_b", "CREATE TABLE b (a_id int REFERENCES a (id));")
    write(tmp_path, "010_a", "CREATE TABLE a (id int PRIMARY KEY);")

    applied: Final = (deploy(tmp_path), deploy(tmp_path))

    assert applied == (2, 0)
    assert read_rows(
        "SELECT migration_name, applied_steps_count, finished_at IS NOT NULL AS finished "
        "FROM _prisma_migrations ORDER BY started_at",
        (),
    ) == [
        {"migration_name": "010_a", "applied_steps_count": 1, "finished": True},
        {"migration_name": "020_b", "applied_steps_count": 1, "finished": True},
    ]


def test_a_failed_migration_reports_its_name_sqlstate_and_server_message(tmp_path: Path) -> None:
    write(tmp_path, "010_bad", "INSERT INTO missing VALUES (1);")

    with pytest.raises(_native.RustMigrationError) as failure:
        deploy(tmp_path)

    kind, _, migration, sqlstate, _, logs, _ = FAILURE.validate_python(failure.value.args)
    assert (kind, migration, sqlstate) == ("migration_failed", "010_bad", "42P01")
    assert logs is not None and "missing" in logs


def test_builds_a_concurrent_index_in_the_schema_the_url_names(tmp_path: Path) -> None:
    write(tmp_path, "010_t", "CREATE TABLE t (c int);")
    write(tmp_path, "020_t_c_idx", "CREATE INDEX CONCURRENTLY t_c_idx ON t (c);")

    applied: Final = deploy(tmp_path, url=f"{os.environ['DATABASE_URL']}?schema=tenant")

    assert applied == 2
    assert read_rows(
        "SELECT n.nspname AS schema, i.indisvalid AS valid FROM pg_index i "
        "JOIN pg_class c ON c.oid = i.indexrelid JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE c.relname = 't_c_idx'",
        (),
    ) == [{"schema": "tenant", "valid": True}]


def test_refuses_a_setting_the_connection_cannot_enforce_before_connecting(tmp_path: Path) -> None:
    write(tmp_path, "010_a", "CREATE TABLE a (id int);")

    with pytest.raises(ValueError, match="channel_binding"):
        deploy(tmp_path, url=f"{os.environ['DATABASE_URL']}?channel_binding=require")

    assert read_rows("SELECT to_regclass('_prisma_migrations')::text AS ledger", ()) == [{"ledger": None}]


def test_the_deadline_cancels_a_statement_on_the_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path, "010_t", "CREATE TABLE t (c int);")
    deploy(tmp_path)
    write(tmp_path, "020_t_c_idx", "CREATE INDEX CONCURRENTLY t_c_idx ON t (c);")

    with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        holder.execute("LOCK TABLE t IN SHARE UPDATE EXCLUSIVE MODE")
        started: Final = time.monotonic()
        monkeypatch.setenv("LITELLM_PRISMA_MIGRATE_DEPLOY_TIMEOUT", "3")
        with pytest.raises(_native.RustMigrationError) as failure:
            deploy(tmp_path)
        elapsed: Final = time.monotonic() - started

    kind, _, migration, sqlstate, _, _, _ = FAILURE.validate_python(failure.value.args)
    assert (kind, migration, sqlstate) == ("migration_failed", "020_t_c_idx", "57014")
    assert_enforced_within(elapsed, configured=3, slack=CANCEL_SLACK_SECONDS)
    assert (
        read_rows(
            "SELECT pid FROM pg_stat_activity WHERE datname = current_database() AND state = 'active' AND query LIKE %s",
            ("/*litellm-migration:%",),
        )
        == []
    )


def test_migrating_leaves_the_process_free_to_fork_its_workers(tmp_path: Path) -> None:
    write(tmp_path, "010_a", "CREATE TABLE a (id int);")
    script: Final = (
        "from litellm.rust_bridge import _native\n"
        "_native.reserve_process_for_forking()\n"
        f"applied = _native.migration_deploy({os.environ['DATABASE_URL']!r}, None, {str(tmp_path)!r})\n"
        "print(applied, _native.process_state_started())\n"
    )

    child: Final = run_child_interpreter(script, timeout=120)

    assert (child.returncode, child.stdout.strip()) == (0, "1 False"), child.stderr


def test_each_applied_migration_is_logged_on_the_proxy_extras_logger(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write(tmp_path, "010_a", "CREATE TABLE a (id int);")

    with caplog.at_level(logging.INFO, logger="litellm_proxy_extras"):
        deploy(tmp_path)

    applied: Final = [
        getattr(record, RUST_FIELDS_RECORD_ATTR, {}).get("migration")
        for record in caplog.records
        if record.name == "litellm_proxy_extras" and record.getMessage() == "applying migration"
    ]
    assert applied == ["010_a"]
