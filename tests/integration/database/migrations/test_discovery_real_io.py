import os
from pathlib import Path
from typing import Final
from uuid import UUID, uuid4

import psycopg
import pytest

MIGRATION: Final = (
    Path(__file__).resolve().parents[4]
    / "litellm/proxy-extras/litellm_proxy_extras/migrations/20261222090000_resource_discovery/migration.sql"
)


def insert_source(db: psycopg.Connection, name: str, scope: str) -> UUID:
    source: Final = uuid4()
    db.execute(
        """INSERT INTO "LiteLLM_ResourceDiscoverySource"
        (source_id, name, scope, credential_name, provider, resource_type, interval_seconds, due)
        VALUES (%s, %s, %s, 'qa', 'aws_agentcore', 'agent', 300, now())""",
        (source, name, scope),
    )
    return source


def test_active_sources_share_one_claim_in_the_database() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        db.execute(MIGRATION.read_bytes())
        first: Final = insert_source(db, "sales", "east")
        second: Final = insert_source(db, "billing", "west")
        db.execute(MIGRATION.read_bytes())
        claim: Final = 'UPDATE "LiteLLM_ResourceDiscoverySource" SET scan_id=%s WHERE source_id=%s'
        assert db.execute(claim, (uuid4(), first)).rowcount == 1
        with pytest.raises(psycopg.errors.UniqueViolation), db.transaction():
            db.execute(claim, (uuid4(), second))
        for name, scope in (("sales", "new"), ("new", "east")):
            with pytest.raises(psycopg.errors.UniqueViolation), db.transaction():
                insert_source(db, name, scope)
        db.execute("""UPDATE "LiteLLM_ResourceDiscoverySource" SET state='retired' WHERE source_id=%s""", (second,))
        assert insert_source(db, "billing", "west") != second


def test_inventory_key_includes_source_resource_type_and_external_id() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        db.execute(MIGRATION.read_bytes())
        first: Final = insert_source(db, "sales", "east")
        second: Final = insert_source(db, "billing", "west")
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
        db.execute(MIGRATION.read_bytes())
        with pytest.raises(psycopg.errors.UniqueViolation), db.transaction():
            db.execute(insert, (first, "agent", "one"))
        restrict_errors_across_postgres_versions: Final = (
            psycopg.errors.ForeignKeyViolation,
            psycopg.errors.RestrictViolation,
        )
        with pytest.raises(restrict_errors_across_postgres_versions), db.transaction():
            db.execute('DELETE FROM "LiteLLM_ResourceDiscoverySource" WHERE source_id=%s', (first,))
