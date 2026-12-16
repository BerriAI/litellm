import os
import subprocess
from pathlib import Path
from typing import Final
from uuid import UUID, uuid4

import psycopg
import pytest
from litellm_proxy_extras.migration_lock import held_migration_lock
from litellm_proxy_extras.utils import ProxyExtrasDBManager
from psycopg import sql

MIGRATIONS: Final = Path(__file__).resolve().parents[4] / "litellm/proxy-extras/litellm_proxy_extras/migrations"
SOURCE: Final = MIGRATIONS / "20261215090000_resource_discovery/migration.sql"


def insert_source(db: psycopg.Connection, installation: UUID, name: str, scope: str) -> UUID:
    source: Final = uuid4()
    db.execute(
        """INSERT INTO "LiteLLM_ResourceDiscoverySource"
        (source_id, installation_id, name, scope, quota, identity_ref, provider, resource_type, interval_seconds, due)
        VALUES (%s, %s, %s, %s, 'shared', 'qa', 'aws_agentcore', 'agent', 300, now())""",
        (source, installation, name, scope),
    )
    return source


def test_active_sources_share_one_claim_per_installation() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        db.execute(SOURCE.read_bytes())
        installation: Final = uuid4()
        first: Final = insert_source(db, installation, "sales", "east")
        second: Final = insert_source(db, installation, "billing", "west")
        other: Final = insert_source(db, uuid4(), "sales", "east")
        db.execute(SOURCE.read_bytes())
        claim: Final = 'UPDATE "LiteLLM_ResourceDiscoverySource" SET scan_id=%s WHERE source_id=%s'
        assert db.execute(claim, (uuid4(), first)).rowcount == 1
        assert db.execute(claim, (uuid4(), other)).rowcount == 1
        with pytest.raises(psycopg.errors.UniqueViolation), db.transaction():
            db.execute(claim, (uuid4(), second))
        for name, scope in (("sales", "new"), ("new", "east")):
            with pytest.raises(psycopg.errors.UniqueViolation), db.transaction():
                insert_source(db, installation, name, scope)
        db.execute("""UPDATE "LiteLLM_ResourceDiscoverySource" SET state='retired' WHERE source_id=%s""", (second,))
        assert insert_source(db, installation, "billing", "west") != second


@pytest.mark.parametrize("discovery_only", [False, True])
def test_push_restores_migration_indexes_in_selected_schema(
    monkeypatch: pytest.MonkeyPatch, discovery_only: bool
) -> None:
    def repair() -> bool:
        return ProxyExtrasDBManager.repair_invalid_indexes(discovery_only=discovery_only)

    schema: Final = "push_" + uuid4().hex
    url: Final = os.environ["DATABASE_URL"]
    monkeypatch.setenv("DATABASE_URL", url + ("&" if "?" in url else "?") + "schema=" + schema)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    with psycopg.connect(url, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
            with db.transaction():
                db.execute(SOURCE.read_bytes())
            indexes: Final = "SELECT indexdef FROM pg_indexes WHERE schemaname=%s ORDER BY indexname"
            migrated: Final = db.execute(indexes, (schema,)).fetchall()
            monkeypatch.setenv("LITELLM_MIGRATION_LOCK_TIMEOUT", "1")
            with held_migration_lock(db) as held:
                assert held
                assert repair()
            with db.transaction():
                insert_source(db, uuid4(), "writer", "east")
                assert repair()
            db.execute("DROP INDEX discovery_claim, discovery_name, discovery_scope")
            before_repair: Final = db.execute(indexes, (schema,)).fetchall()
            assert len(before_repair) == len(migrated) - 3
            with held_migration_lock(db) as acquired:
                assert acquired
                assert repair() is False
                assert db.execute(indexes, (schema,)).fetchall() == before_repair
            with db.transaction():
                insert_source(db, uuid4(), "second", "west")
                assert repair() is False
                assert db.execute(indexes, (schema,)).fetchall() == before_repair
            assert repair()
            assert repair()
            assert db.execute(indexes, (schema,)).fetchall() == migrated
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.parametrize(
    "initial", ["prior", "source_only", "drift", "indexed", "missing", "wrong_claim", "wrong_predicate", "duplicates"]
)
def test_default_adoption_only_records_verified_migrations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, initial: str
) -> None:
    schema: Final = "adopt_" + uuid4().hex
    url: Final = os.environ["DATABASE_URL"]
    monkeypatch.setenv("DATABASE_URL", url + ("&" if "?" in url else "?") + "schema=" + schema)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    model: Final = (MIGRATIONS.parent / "schema.prisma").read_text()
    pushed: Final = tmp_path / "schema.prisma"
    pushed.write_text(
        model.partition("model LiteLLM_ResourceDiscoverySource")[0] if initial in ("prior", "drift") else model
    )
    with psycopg.connect(url, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
            subprocess.run(["prisma", "db", "push", "--skip-generate", "--schema", str(pushed)], check=True, timeout=90)
            if initial == "drift":
                db.execute('ALTER TABLE "LiteLLM_Config" ADD COLUMN unexpected text')
                with pytest.raises(RuntimeError, match="Cannot automatically baseline"):
                    ProxyExtrasDBManager.setup_database(True, True)
                assert db.execute("SELECT to_regclass('_prisma_migrations')").fetchone() == (None,)
                return
            if initial == "source_only":
                db.execute(sql.SQL("DROP TABLE {}").format(sql.Identifier("LiteLLM_ResourceDiscoveryInventory")))
            if initial == "duplicates":
                installation: Final = uuid4()
                insert_source(db, installation, "duplicate", "east")
                insert_source(db, installation, "duplicate", "west")
                accepted, refusal = ProxyExtrasDBManager.migration_dry_run_summary()
                assert not accepted and "discovery_name" in refusal
                assert db.execute(
                    "SELECT to_regclass('discovery_claim'), to_regclass('_prisma_migrations')"
                ).fetchone() == (None, None)
                return
            if initial in ("prior", "source_only"):
                ok, report = ProxyExtrasDBManager.migration_dry_run_summary()
                assert ok, report
                assert ("20261215090000_resource_discovery:" in report) == (initial == "prior")
                assert "20261215090100_resource_discovery_inventory:" in report
                assert db.execute("SELECT to_regclass('_prisma_migrations')").fetchone() == (None,)
                assert db.execute("""SELECT to_regclass('"LiteLLM_ResourceDiscoveryInventory"')""").fetchone() == (
                    None,
                )
                source = db.execute(
                    """SELECT to_regclass('"LiteLLM_ResourceDiscoverySource"') IS NOT NULL"""
                ).fetchone()
                assert source == (initial == "source_only",)
                assert db.execute("SELECT to_regclass('discovery_name')").fetchone() == (None,)
            if initial in ("wrong_claim", "wrong_predicate"):
                db.execute(
                    'CREATE UNIQUE INDEX discovery_claim ON "LiteLLM_ResourceDiscoverySource"(source_id) WHERE scan_id IS NOT NULL'
                    if initial == "wrong_claim"
                    else 'CREATE UNIQUE INDEX discovery_claim ON "LiteLLM_ResourceDiscoverySource"(installation_id) WHERE scan_id IS NULL'
                )
                accepted, refusal = ProxyExtrasDBManager.migration_dry_run_summary()
                assert not accepted and "does not match" in refusal
                assert db.execute("SELECT to_regclass('discovery_name')").fetchone() == (None,)
                assert ProxyExtrasDBManager.setup_database(True, True)
                assert db.execute("SELECT to_regclass('_prisma_migrations')").fetchone() == (None,)
                db.execute("DROP INDEX discovery_claim")
            if initial == "indexed":
                assert ProxyExtrasDBManager.repair_invalid_indexes()
            if initial in ("indexed", "missing"):
                with db.transaction():
                    insert_source(db, uuid4(), "writer", "east")
                    if initial == "missing":
                        accepted, refusal = ProxyExtrasDBManager.migration_dry_run_summary()
                        assert not accepted and "locked" in refusal
                    assert ProxyExtrasDBManager.setup_database(True, True)
                    ledger = db.execute("SELECT to_regclass('_prisma_migrations') IS NOT NULL").fetchone()
                    assert ledger == (initial == "indexed",)
                if initial == "missing":
                    ok, report = ProxyExtrasDBManager.migration_dry_run_summary()
                    assert ok, report
                    assert db.execute("SELECT to_regclass('discovery_name')").fetchone() == (None,)
            assert ProxyExtrasDBManager.setup_database(True, True)
            assert db.execute("SELECT count(*) FROM _prisma_migrations WHERE finished_at IS NOT NULL").fetchone() == (
                len(tuple(MIGRATIONS.glob("*/migration.sql"))),
            )
            assert db.execute(
                "SELECT count(*) FROM pg_indexes WHERE schemaname=%s AND indexname IN ('discovery_claim','discovery_scope','discovery_name')",
                (schema,),
            ).fetchone() == (3,)
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_inventory_key_includes_source_resource_type_and_external_id() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        db.execute(SOURCE.read_bytes())
        migration: Final = MIGRATIONS / "20261215090100_resource_discovery_inventory/migration.sql"
        db.execute(migration.read_bytes())
        installation: Final = uuid4()
        first: Final = insert_source(db, installation, "sales", "east")
        second: Final = insert_source(db, installation, "billing", "west")
        insert: Final = """INSERT INTO "LiteLLM_ResourceDiscoveryInventory"
            (source_id, resource_type, external_id, name, first_seen, last_seen)
            VALUES (%s, %s, %s, 'test', now(), now())"""
        for source, kind, agent in (
            (first, "agent", "one"),
            (first, "agent", "two"),
            (first, "other", "one"),
            (second, "agent", "one"),
        ):
            assert db.execute(insert, (source, kind, agent)).rowcount == 1
        db.execute(migration.read_bytes())
        with pytest.raises(psycopg.errors.UniqueViolation), db.transaction():
            db.execute(insert, (first, "agent", "one"))
        with pytest.raises(psycopg.errors.ForeignKeyViolation), db.transaction():
            db.execute('DELETE FROM "LiteLLM_ResourceDiscoverySource" WHERE source_id=%s', (first,))
