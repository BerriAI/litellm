import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Final, LiteralString, TypeAlias

import psycopg
import pytest
from litellm_proxy_extras import utils
from psycopg.rows import DictRow, dict_row

from litellm.proxy.db.db_url_settings import add_missing_query_params
from litellm.proxy.db.prisma_client import PrismaManager
from tests.integration._support.database import read_rows, scratch_database, write_rows

Rows: TypeAlias = tuple[Mapping[str, object], ...]
DECIDED_AT: Final = datetime(2026, 12, 11, tzinfo=timezone.utc)
PRISMA_DIR: Final = Path(__file__).resolve().parents[3] / "litellm" / "proxy-extras" / "litellm_proxy_extras"
MIGRATION: Final = "20261211000000_add_resource_versions"
SHIPPED: Final = tuple(sorted(path.name for path in (PRISMA_DIR / "migrations").iterdir() if path.is_dir()))
AGENT_IDS: Final = ("agent-a", "agent-b", "agent-c")
INSERT_AGENT: Final = (
    'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by, spend) '
    "VALUES (%s, %s, '{\"url\": \"https://upstream.example\"}', 'admin', 'admin', 1.5)"
)
INSERT_VERSION: Final = (
    'INSERT INTO "LiteLLM_ResourceVersion" (id, resource_type, resource_id, config, made_from, version, status, '
    "created_by, decided_by, decided_at) VALUES (%s, %s, %s, %s, 0, %s, %s, 'alice', %s, %s)"
)


def _use_database(monkeypatch: pytest.MonkeyPatch, database_url: str) -> None:
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.delenv("DIRECT_URL", raising=False)


def _prisma(database_url: str, directory: Path, *args: str) -> None:
    subprocess.run(
        [sys.executable, "-I", "-m", "prisma", *args, "--schema", str(directory / "schema.prisma")],
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "DATABASE_URL": database_url},
    )


def _migrate(database_url: str, directory: Path, migrations: tuple[str, ...]) -> None:
    (directory / "migrations").mkdir(parents=True)
    shutil.copy(PRISMA_DIR / "schema.prisma", directory / "schema.prisma")
    shutil.copy(PRISMA_DIR / "migrations" / "migration_lock.toml", directory / "migrations" / "migration_lock.toml")
    for name in migrations:
        shutil.copytree(PRISMA_DIR / "migrations" / name, directory / "migrations" / name)
    _prisma(database_url, directory, "migrate", "deploy")


def _agents(database_url: str) -> Rows:
    with psycopg.Connection[DictRow].connect(database_url, row_factory=dict_row) as connection:
        return tuple(connection.execute('SELECT * FROM "LiteLLM_AgentsTable" ORDER BY agent_id').fetchall())


def _history_ids(database_url: str) -> Rows:
    return tuple(read_rows('SELECT id FROM "LiteLLM_ResourceVersion" ORDER BY id', (), database_url=database_url))


@pytest.fixture(scope="module")
def upgraded(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, Rows]]:
    with scratch_database("resource_versions") as database_url:
        _migrate(database_url, tmp_path_factory.mktemp("before"), tuple(name for name in SHIPPED if name < MIGRATION))
        for agent_id in AGENT_IDS:
            write_rows(INSERT_AGENT, (agent_id, agent_id), database_url=database_url)
        before: Final = _agents(database_url)
        _migrate(database_url, tmp_path_factory.mktemp("after"), SHIPPED)
        assert _history_ids(database_url) == ()
        yield database_url, before


def test_upgrade_gives_every_agent_version_zero_and_changes_nothing_else(
    upgraded: tuple[str, Rows],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_url, before = upgraded
    _use_database(monkeypatch, database_url)
    assert utils.ProxyExtrasDBManager.run_migration_job(use_migrate=True, use_v2_resolver=True)
    after: Final = _agents(database_url)
    assert [row["version"] for row in after] == [0, 0, 0]
    assert tuple({column: value for column, value in row.items() if column != "version"} for row in after) == before


def _insert_version(
    database_url: str,
    row_id: str,
    version: int | None,
    status: str,
    decided_by: str | None,
    decided: bool,
    *,
    resource: tuple[str, str] = ("agent", "agent-a"),
    config: str | None = "{}",
) -> None:
    decided_at: Final = DECIDED_AT if decided else None
    write_rows(
        INSERT_VERSION, (row_id, *resource, config, version, status, decided_by, decided_at), database_url=database_url
    )


@pytest.mark.parametrize(
    ("damage", "missing"),
    [
        ('ALTER TABLE "LiteLLM_AgentsTable" DROP COLUMN version', "LiteLLM_AgentsTable.version"),
        ('DROP TABLE "LiteLLM_ResourceVersion"', "LiteLLM_ResourceVersion"),
    ],
)
def test_ledgerless_recovery_cannot_reset_a_versioned_agent(
    monkeypatch: pytest.MonkeyPatch, damage: LiteralString, missing: str
) -> None:
    with scratch_database("partial_restore") as database_url:
        _use_database(monkeypatch, database_url)
        _prisma(database_url, PRISMA_DIR, "db", "push", "--skip-generate")
        write_rows(INSERT_AGENT, ("agent-a", "invoice"), database_url=database_url)
        write_rows('UPDATE "LiteLLM_AgentsTable" SET version = 1', (), database_url=database_url)
        _insert_version(database_url, "v1", 1, "deployed", "reviewer", True)
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute(damage)
            for migrate in (False, True):
                ok, message = PrismaManager.migration_dry_run_summary(use_migrate=migrate)
                assert not ok and missing in message, message
                with pytest.raises(RuntimeError, match=missing):
                    PrismaManager.setup_database(use_migrate=migrate, use_v2_resolver=True)
            assert connection.execute("SELECT to_regclass('_prisma_migrations')").fetchone() == (None,)


def test_a_version_zero_edit_keeps_its_base_and_the_default_snapshot_format(upgraded: tuple[str, Rows]) -> None:
    database_url, _ = upgraded
    _insert_version(database_url, "legacy-edit", None, "proposed", None, False)
    with psycopg.connect(database_url) as connection:
        assert connection.execute(
            'SELECT made_from, schema_version, restored_from FROM "LiteLLM_ResourceVersion" WHERE id = %s',
            ("legacy-edit",),
        ).fetchall() == [(0, 1, None)]


def _assert_history_checks(database_url: str) -> None:
    with pytest.raises(psycopg.errors.CheckViolation, match="LiteLLM_ResourceVersion_deployed_has_version"):
        _insert_version(database_url, "missing-version", None, "deployed", "alice", True)
    with pytest.raises(psycopg.errors.CheckViolation, match="LiteLLM_ResourceVersion_proposed_is_undecided"):
        _insert_version(database_url, "already-decided", None, "proposed", "alice", False)


@pytest.mark.parametrize(
    "statement",
    ('ALTER TABLE "LiteLLM_AgentsTable" DROP COLUMN "version"', 'DROP TABLE "LiteLLM_ResourceVersion"'),
)
def test_older_schema_push_cannot_drop_version_storage(upgraded: tuple[str, Rows], statement: LiteralString) -> None:
    database_url, _ = upgraded
    with psycopg.connect(database_url) as connection, connection.transaction(force_rollback=True):
        with pytest.raises(psycopg.errors.DependentObjectsStillExist), connection.transaction():
            connection.execute(statement)
        assert connection.execute('SELECT * FROM "LiteLLM_ResourceVersion_storage_guard"').fetchall() == []


@pytest.mark.parametrize(("migrate", "v2"), [(False, False), (True, False), (True, True)])
def test_first_start_creates_version_storage_in_a_missing_schema(
    monkeypatch: pytest.MonkeyPatch, migrate: bool, v2: bool
) -> None:
    with scratch_database("history_tenant") as database_url:
        _use_database(monkeypatch, add_missing_query_params(database_url, {"schema": "tenant"}))
        assert PrismaManager.setup_database(use_migrate=migrate, use_v2_resolver=v2)
        with psycopg.connect(database_url) as connection:
            assert (
                connection.execute('SELECT version FROM tenant."LiteLLM_ResourceVersion_storage_guard"').fetchall()
                == []
            )
            assert connection.execute('SELECT version FROM tenant."LiteLLM_ResourceVersion"').fetchall() == []
            assert connection.execute("SELECT to_regclass('public.\"LiteLLM_ResourceVersion\"')").fetchone() == (None,)


def test_fresh_migration_starts_with_no_history() -> None:
    with scratch_database("history_fresh") as database_url:
        _prisma(database_url, PRISMA_DIR, "migrate", "deploy")
        assert _history_ids(database_url) == ()


@pytest.mark.parametrize(
    ("damage", "missing"),
    (
        ('ALTER TABLE "LiteLLM_AgentsTable" DROP COLUMN version', "LiteLLM_AgentsTable.version"),
        ('ALTER TABLE "LiteLLM_AgentsTable" ALTER version SET DEFAULT 1', "LiteLLM_AgentsTable.version"),
        ('DROP TABLE "LiteLLM_ResourceVersion"', "LiteLLM_ResourceVersion"),
        ('ALTER TABLE "LiteLLM_ResourceVersion" DROP COLUMN config', "LiteLLM_ResourceVersion.config"),
        (
            'ALTER TABLE "LiteLLM_ResourceVersion" DROP CONSTRAINT "LiteLLM_ResourceVersion_deployed_has_version", '
            'ADD CONSTRAINT "LiteLLM_ResourceVersion_deployed_has_version" CHECK (true)',
            "LiteLLM_ResourceVersion_deployed_has_version",
        ),
        (
            'ALTER TABLE "LiteLLM_ResourceVersion" DROP CONSTRAINT "LiteLLM_ResourceVersion_proposed_is_undecided", '
            'ADD CONSTRAINT "LiteLLM_ResourceVersion_proposed_is_undecided" CHECK (decided_by IS NULL)',
            "LiteLLM_ResourceVersion_proposed_is_undecided",
        ),
        (
            'DROP INDEX "LiteLLM_ResourceVersion_created_by_created_at_idx"; '
            'CREATE INDEX "LiteLLM_ResourceVersion_created_by_created_at_idx" '
            'ON "LiteLLM_ResourceVersion" (created_by, lower(status), created_at)',
            "LiteLLM_ResourceVersion_created_by_created_at_idx",
        ),
        (
            'ALTER TABLE "LiteLLM_ResourceVersion" DROP CONSTRAINT "LiteLLM_ResourceVersion_deployed_has_version"',
            "LiteLLM_ResourceVersion_deployed_has_version",
        ),
        (
            'ALTER TABLE "LiteLLM_ResourceVersion" DROP CONSTRAINT "LiteLLM_ResourceVersion_proposed_is_undecided", '
            'ADD CONSTRAINT "LiteLLM_ResourceVersion_proposed_is_undecided" CHECK (decided_by IS NULL) NOT VALID',
            "LiteLLM_ResourceVersion_proposed_is_undecided",
        ),
        (
            'DROP INDEX "LiteLLM_ResourceVersion_resource_type_resource_id_version_key"',
            "LiteLLM_ResourceVersion_resource_type_resource_id_version_key",
        ),
        (
            'ALTER TABLE "LiteLLM_ResourceVersion" DROP CONSTRAINT "LiteLLM_ResourceVersion_review_team_id_fkey"',
            "LiteLLM_ResourceVersion_review_team_id_fkey",
        ),
        (
            'DROP INDEX "LiteLLM_ResourceVersion_review_team_id_idx"',
            "LiteLLM_ResourceVersion_review_team_id_idx",
        ),
        (
            'DROP INDEX "LiteLLM_ResourceVersion_status_created_at_id_idx"',
            "LiteLLM_ResourceVersion_status_created_at_id_idx",
        ),
        (
            'DROP INDEX "LiteLLM_ResourceVersion_created_by_created_at_idx"',
            "LiteLLM_ResourceVersion_created_by_created_at_idx",
        ),
        (
            'ALTER TABLE "LiteLLM_ResourceVersion" DROP CONSTRAINT "LiteLLM_ResourceVersion_pkey"',
            "ResourceVersion_pkey",
        ),
    ),
)
def test_completed_migration_with_missing_storage_blocks_preflight_and_startup(
    monkeypatch: pytest.MonkeyPatch, damage: LiteralString, missing: str
) -> None:
    with scratch_database("history_drift") as database_url:
        _use_database(monkeypatch, database_url)
        _prisma(database_url, PRISMA_DIR, "migrate", "deploy")
        assert PrismaManager.migration_dry_run_summary()[0]
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute('DROP VIEW IF EXISTS "LiteLLM_ResourceVersion_storage_guard"')
            guard_ok, guard_message = PrismaManager.migration_dry_run_summary(use_migrate=False)
            assert not guard_ok and "LiteLLM_ResourceVersion_storage_guard" in guard_message
            connection.execute(damage)
            ledger: Final = 'SELECT * FROM "_prisma_migrations" ORDER BY id'
            before: Final = connection.execute(ledger).fetchall()
            ok, message = PrismaManager.migration_dry_run_summary()
            assert not ok, message
            assert MIGRATION in message and missing in message
            assert PrismaManager.migration_dry_run_summary(use_migrate=False) == (False, message)
            for v2 in (False, True):
                with pytest.raises(RuntimeError) as error:
                    PrismaManager.setup_database(use_migrate=True, use_v2_resolver=v2)
                assert str(error.value) == message
                with pytest.raises(RuntimeError, match=missing):
                    utils.ProxyExtrasDBManager.setup_database(use_migrate=False, use_v2_resolver=v2)
            with pytest.raises(RuntimeError, match=missing):
                PrismaManager.setup_database(use_migrate=False)
            assert PrismaManager.migration_dry_run_summary() == (False, message)
            assert connection.execute(ledger).fetchall() == before


@pytest.mark.parametrize(
    ("damage", "missing"),
    [
        ('ALTER TABLE "LiteLLM_AgentsTable" ALTER version DROP NOT NULL', "LiteLLM_AgentsTable.version"),
        ('ALTER TABLE "LiteLLM_ResourceVersion" DROP COLUMN config', "LiteLLM_ResourceVersion.config"),
        (
            'DROP INDEX "LiteLLM_ResourceVersion_resource_type_resource_id_version_key"; '
            'CREATE INDEX "LiteLLM_ResourceVersion_resource_type_resource_id_version_key" '
            'ON "LiteLLM_ResourceVersion" (resource_type, resource_id, version)',
            "LiteLLM_ResourceVersion_resource_type_resource_id_version_key",
        ),
    ],
)
def test_first_start_refuses_incompatible_storage_before_adoption(
    monkeypatch: pytest.MonkeyPatch, damage: LiteralString, missing: str
) -> None:
    with scratch_database("history_adoption_drift") as database_url:
        _use_database(monkeypatch, database_url)
        _prisma(database_url, PRISMA_DIR, "db", "push", "--skip-generate")
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute(damage)
            for migrate in (True, False):
                ok, message = PrismaManager.migration_dry_run_summary(use_migrate=migrate)
                assert not ok and missing in message, message
                with pytest.raises(RuntimeError, match=missing):
                    PrismaManager.setup_database(use_migrate=migrate, use_v2_resolver=True)
            assert connection.execute("SELECT to_regclass('_prisma_migrations')").fetchone() == (None,)


@pytest.mark.parametrize(
    ("restriction", "name"),
    [
        ("ADD COLUMN must_supply TEXT NOT NULL", "must_supply"),
        ("ADD CONSTRAINT one_request UNIQUE(resource_type, resource_id)", "one_request"),
    ],
)
def test_history_rejects_extra_requirements_that_prevent_proposals(
    monkeypatch: pytest.MonkeyPatch, restriction: LiteralString, name: str
) -> None:
    with scratch_database("history_requirements") as database_url:
        _use_database(monkeypatch, database_url)
        _prisma(database_url, PRISMA_DIR, "migrate", "deploy")
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute(
                'ALTER TABLE "LiteLLM_ResourceVersion" ADD COLUMN optional TEXT, '
                "ADD COLUMN revision INT NOT NULL DEFAULT 0, ADD UNIQUE(id, status)"
            )
            assert PrismaManager.migration_dry_run_summary()[0]
            connection.execute('ALTER TABLE "LiteLLM_ResourceVersion" ' + restriction)
            ok, message = PrismaManager.migration_dry_run_summary()
            assert not ok and name in message, message
            with pytest.raises(RuntimeError, match=name):
                PrismaManager.setup_database(use_migrate=True, use_v2_resolver=True)


def test_version_must_be_part_of_the_unique_key(monkeypatch: pytest.MonkeyPatch) -> None:
    with scratch_database("history_include") as database_url:
        _use_database(monkeypatch, database_url)
        with psycopg.connect(database_url, autocommit=True) as connection:
            _prisma(database_url, PRISMA_DIR, "migrate", "deploy")
            assert PrismaManager.migration_dry_run_summary()[0]
            # PostgreSQL 11+ can store version without using it for uniqueness.
            replacement: Final = (
                'DROP INDEX "LiteLLM_ResourceVersion_resource_type_resource_id_version_key"; '
                'CREATE UNIQUE INDEX "LiteLLM_ResourceVersion_resource_type_resource_id_version_key" '
                'ON "LiteLLM_ResourceVersion" (resource_type, resource_id)'
            )
            if connection.info.server_version >= 110000:
                connection.execute(replacement + " INCLUDE (version)")
            else:
                connection.execute(replacement)
            ok, message = PrismaManager.migration_dry_run_summary()
            assert not ok and "LiteLLM_ResourceVersion_resource_type_resource_id_version_key" in message
            assert PrismaManager.migration_dry_run_summary(use_migrate=False) == (False, message)
            with pytest.raises(RuntimeError, match="LiteLLM_ResourceVersion_resource_type_resource_id_version_key"):
                PrismaManager.setup_database(use_migrate=True, use_v2_resolver=True)


def test_a_guard_view_must_depend_on_both_version_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    with scratch_database("history_guard") as database_url:
        _use_database(monkeypatch, database_url)
        _prisma(database_url, PRISMA_DIR, "migrate", "deploy")
        _insert_version(database_url, "preserved", 1, "deployed", "alice", True)
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute(
                'CREATE OR REPLACE VIEW "LiteLLM_ResourceVersion_storage_guard" AS '
                'SELECT version FROM "LiteLLM_AgentsTable" WHERE FALSE'
            )
            ok, message = PrismaManager.migration_dry_run_summary()
            assert not ok and "LiteLLM_ResourceVersion_storage_guard" in message
            with pytest.raises(RuntimeError, match="LiteLLM_ResourceVersion_storage_guard"):
                PrismaManager.setup_database(use_migrate=True, use_v2_resolver=True)
            assert _history_ids(database_url) == ({"id": "preserved"},)


def test_a_pushed_schema_with_a_weakened_check_cannot_be_baselined(monkeypatch: pytest.MonkeyPatch) -> None:
    with scratch_database("history_wrong_check") as database_url:
        _use_database(monkeypatch, database_url)
        _prisma(database_url, PRISMA_DIR, "db", "push", "--skip-generate")
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute(
                'ALTER TABLE "LiteLLM_ResourceVersion" ADD CONSTRAINT '
                '"LiteLLM_ResourceVersion_deployed_has_version" CHECK (true)'
            )
            migration: Final = (PRISMA_DIR / "migrations" / MIGRATION / "migration.sql").read_bytes()
            with pytest.raises(psycopg.errors.RaiseException, match="LiteLLM_ResourceVersion_deployed_has_version"):
                connection.execute(migration)
            for migrate in (False, True):
                ok, message = PrismaManager.migration_dry_run_summary(use_migrate=migrate)
                assert not ok and "LiteLLM_ResourceVersion_deployed_has_version" in message
                with pytest.raises(RuntimeError, match="LiteLLM_ResourceVersion_deployed_has_version"):
                    PrismaManager.setup_database(use_migrate=migrate, use_v2_resolver=True)
            assert connection.execute("SELECT to_regclass('_prisma_migrations')").fetchone() == (None,)


def test_proxy_schema_push_enforces_history_checks_on_every_start(monkeypatch: pytest.MonkeyPatch) -> None:
    with scratch_database("history_push") as database_url:
        _use_database(monkeypatch, database_url)
        assert PrismaManager.setup_database(use_migrate=False)
        assert _history_ids(database_url) == ()
        _assert_history_checks(database_url)
        _insert_version(database_url, "kept", 1, "deployed", "alice", True)
        with psycopg.connect(database_url) as writer:
            writer.execute('LOCK TABLE "LiteLLM_AgentsTable", "LiteLLM_ResourceVersion" IN ROW EXCLUSIVE MODE')
            assert PrismaManager.setup_database(use_migrate=False)
        assert _history_ids(database_url) == ({"id": "kept"},)
        _assert_history_checks(database_url)


@pytest.mark.parametrize("initial_state", ["matching", "missing_table", "invalid_proposal"])
def test_legacy_recovery_applies_history_checks_before_resolving_migrations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, initial_state: str
) -> None:
    with scratch_database("history_recovery") as database_url:
        _prisma(database_url, PRISMA_DIR, "db", "push", "--skip-generate")
        if initial_state == "missing_table":
            write_rows('DROP TABLE "LiteLLM_ResourceVersion"', (), database_url=database_url)
        _use_database(monkeypatch, database_url)
        monkeypatch.delenv("LITELLM_MIGRATION_DIR", raising=False)
        monkeypatch.setattr(utils, "__file__", str(tmp_path / "utils.py"))
        shutil.copy(PRISMA_DIR / "schema.prisma", tmp_path)
        shutil.copytree(PRISMA_DIR / "migrations" / MIGRATION, tmp_path / "migrations" / MIGRATION)
        if initial_state == "invalid_proposal":
            _insert_version(database_url, "repair", None, "proposed", "alice", False)
            assert not PrismaManager.setup_database(use_migrate=True)
            assert read_rows("SELECT to_regclass('_prisma_migrations') AS ledger", (), database_url=database_url) == [
                {"ledger": None}
            ]
            write_rows('UPDATE "LiteLLM_ResourceVersion" SET decided_by = NULL', (), database_url=database_url)
        assert PrismaManager.setup_database(use_migrate=True)
        assert _history_ids(database_url) == (({"id": "repair"},) if initial_state == "invalid_proposal" else ())
        assert read_rows(
            "SELECT migration_name FROM _prisma_migrations ORDER BY migration_name", (), database_url=database_url
        ) == [
            {"migration_name": "0_init"},
            {"migration_name": MIGRATION},
        ]
        _assert_history_checks(database_url)


def test_preflight_rejects_invalid_history_without_changing_a_pushed_database(monkeypatch: pytest.MonkeyPatch) -> None:
    with scratch_database("history_preflight") as database_url:
        _prisma(database_url, PRISMA_DIR, "db", "push", "--skip-generate")
        _use_database(monkeypatch, database_url)
        _insert_version(database_url, "repair", None, "proposed", "alice", False)
        state: Final = """SELECT id, decided_by, to_regclass('_prisma_migrations'),
                          (SELECT count(*) FROM pg_constraint
                           WHERE conrelid = '"LiteLLM_ResourceVersion"'::regclass AND contype = 'c')
                          FROM "LiteLLM_ResourceVersion" """
        with psycopg.connect(database_url, autocommit=True) as connection:
            for migrate in (False, True):
                ok, message = PrismaManager.migration_dry_run_summary(use_migrate=migrate)
                assert not ok, message
                assert "LiteLLM_ResourceVersion_proposed_is_undecided" in message
            assert connection.execute(state).fetchall() == [("repair", "alice", None, 0)]

            connection.execute('UPDATE "LiteLLM_ResourceVersion" SET decided_by = NULL')
            repaired, summary = PrismaManager.migration_dry_run_summary()
            assert repaired, summary
            assert connection.execute(state).fetchall() == [("repair", None, None, 0)]


def test_v2_adopts_a_pushed_schema_with_history_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    with scratch_database("history_adoption") as database_url:
        _prisma(database_url, PRISMA_DIR, "db", "push", "--skip-generate")
        _use_database(monkeypatch, database_url)
        assert PrismaManager.setup_database(use_migrate=True, use_v2_resolver=True)
        _assert_history_checks(database_url)


def test_replaying_migration_adds_checks_missing_from_a_schema_push() -> None:
    with scratch_database("history_replay") as database_url:
        _prisma(database_url, PRISMA_DIR, "db", "push", "--skip-generate")
        migration: Final = str(PRISMA_DIR / "migrations" / MIGRATION / "migration.sql")
        _prisma(database_url, PRISMA_DIR, "db", "execute", "--file", migration)
        _prisma(database_url, PRISMA_DIR, "db", "execute", "--file", migration)
        assert _history_ids(database_url) == ()
        _assert_history_checks(database_url)


def test_schema_owner_needs_ledger_access_before_upgrading(monkeypatch: pytest.MonkeyPatch) -> None:
    with scratch_database("history_ledger") as database_url, psycopg.connect(database_url, autocommit=True) as owner:
        owner.execute(
            "CREATE TABLE _prisma_migrations (migration_name text, finished_at timestamp, rolled_back_at timestamp)"
        )
        owner.execute("GRANT CREATE ON SCHEMA public TO pg_monitor")
        monkeypatch.setenv("PGOPTIONS", "-c role=pg_monitor")
        with psycopg.connect(database_url) as checker:
            checker.execute('CREATE TABLE "LiteLLM_AgentsTable" (agent_id text PRIMARY KEY)')
        env: Final = {"DATABASE_URL": database_url}
        with pytest.raises(RuntimeError, match=r"SELECT on .*_prisma_migrations"):
            utils.ProxyExtrasDBManager.check_resource_version_storage(env, use_migrate=False)
        owner.execute("GRANT SELECT ON _prisma_migrations TO pg_monitor")
        utils.ProxyExtrasDBManager.check_resource_version_storage(env, use_migrate=False)
        owner.execute("INSERT INTO _prisma_migrations VALUES (%s, now(), NULL)", (MIGRATION,))
        with pytest.raises(RuntimeError, match=r"LiteLLM_AgentsTable\.version"):
            utils.ProxyExtrasDBManager.check_resource_version_storage(env, use_migrate=False)


@pytest.mark.parametrize("quoting", ("on", "off"))
def test_provisioned_push_preflight_needs_no_ledger_select(
    upgraded: tuple[str, Rows], monkeypatch: pytest.MonkeyPatch, quoting: str
) -> None:
    database_url, _ = upgraded
    _use_database(monkeypatch, database_url)
    options: Final = f"-c quote_all_identifiers={quoting} -c search_path=public,pg_catalog"
    monkeypatch.setenv("PGOPTIONS", options)
    ok, message = PrismaManager.migration_dry_run_summary()
    assert ok, message
    monkeypatch.setenv("PGOPTIONS", f"{options} -c role=pg_monitor")
    with psycopg.connect(database_url) as connection:
        assert connection.execute("SELECT has_table_privilege('_prisma_migrations', 'SELECT')").fetchone() == (False,)
    ok, message = PrismaManager.migration_dry_run_summary(use_migrate=False)
    assert ok, message


def test_an_owner_cannot_adopt_history_without_the_downgrade_guard(
    upgraded: tuple[str, Rows],
) -> None:
    database_url, _ = upgraded
    migration: Final = (PRISMA_DIR / "migrations" / MIGRATION / "migration.sql").read_bytes()
    with psycopg.connect(database_url) as connection, connection.transaction(force_rollback=True):
        connection.execute('DROP VIEW "LiteLLM_ResourceVersion_storage_guard"')
        connection.execute('ALTER TABLE "LiteLLM_ResourceVersion" OWNER TO pg_monitor')
        connection.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        connection.execute("SET LOCAL ROLE pg_monitor")
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="LiteLLM_ResourceVersion_storage_guard"):
            connection.execute(migration)


@pytest.mark.parametrize("guard_installed", (False, True))
def test_replay_on_a_provisioned_schema_needs_no_create_privilege(
    upgraded: tuple[str, Rows], guard_installed: bool
) -> None:
    database_url, _ = upgraded
    migration: Final = (PRISMA_DIR / "migrations" / MIGRATION / "migration.sql").read_bytes()
    with psycopg.connect(database_url) as connection, connection.transaction(force_rollback=True):
        if not guard_installed:
            connection.execute('DROP VIEW "LiteLLM_ResourceVersion_storage_guard"')
        connection.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        connection.execute("SET LOCAL ROLE pg_monitor")
        assert connection.execute("SELECT has_schema_privilege('public', 'CREATE')").fetchone() == (False,)
        connection.execute(migration)


VALID_STATES: Final = (
    (None, "proposed", None, False),
    (None, "withdrawn", "alice", True),
    (None, "rejected", "alice", True),
    (1, "deployed", "alice", True),
)


@pytest.mark.parametrize(
    ("version", "status", "decided_by", "decided"),
    [
        state
        for state in product(
            (None, 1), ("proposed", "withdrawn", "rejected", "deployed"), (None, "alice"), (False, True)
        )
        if state not in VALID_STATES
    ],
)
def test_check_constraints_refuse_inconsistent_rows(
    upgraded: tuple[str, Rows],
    version: int | None,
    status: str,
    decided_by: str | None,
    decided: bool,
) -> None:
    database_url, _ = upgraded
    with pytest.raises(psycopg.errors.CheckViolation):
        _insert_version(database_url, f"bad-{uuid.uuid4().hex}", version, status, decided_by, decided)


def test_each_state_is_accepted_and_a_deployed_version_is_unique(
    upgraded: tuple[str, Rows],
) -> None:
    database_url, _ = upgraded
    for version, status, decided_by, decided in VALID_STATES:
        _insert_version(database_url, status, version, status, decided_by, decided)
    _insert_version(database_url, "proposed-2", None, "proposed", None, False)
    _insert_version(database_url, "deployed-7", 7, "deployed", "bob", True)
    _insert_version(database_url, "deleted-8", 8, "deployed", "bob", True, config=None)
    _insert_version(database_url, "other-agent-7", 7, "deployed", "bob", True, resource=("agent", "agent-b"))
    _insert_version(database_url, "other-type-7", 7, "deployed", "bob", True, resource=("mcp_server", "agent-a"))
    with pytest.raises(psycopg.errors.UniqueViolation):
        _insert_version(database_url, "deployed-again", 7, "deployed", "bob", True)
