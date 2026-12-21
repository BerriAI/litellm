import os
from pathlib import Path
from typing import Final

import psycopg
import pytest
from psycopg import sql
from psycopg.errors import CheckViolation, UniqueViolation

MIGRATION: Final = (
    Path(__file__).resolve().parents[4]
    / "litellm/proxy-extras/litellm_proxy_extras/migrations/20261214000000_agent_versions/migration.sql"
)
INSERT: Final = (
    'INSERT INTO "LiteLLM_ResourceVersion" (id, resource_type, resource_id, version, kind, config, created_by) '
    "VALUES (%s, 'agent', 'existing', %s, %s, %s, 'admin')"
)


def test_upgrading_preserves_agents_and_enforces_history_rules() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as db:
        db.execute('CREATE TABLE "LiteLLM_AgentsTable" (agent_id text PRIMARY KEY, spend double precision)')
        db.execute("""INSERT INTO "LiteLLM_AgentsTable" VALUES ('existing', 8)""")
        for _ in range(2):
            with db.transaction():
                db.execute(sql.SQL(MIGRATION.read_text()))

        db.execute("""INSERT INTO "LiteLLM_AgentsTable" (agent_id) VALUES ('later')""")
        assert db.execute(
            'SELECT agent_id, version, spend FROM "LiteLLM_AgentsTable" ORDER BY agent_id'
        ).fetchall() == [
            ("existing", 0, 8),
            ("later", 0, None),
        ]
        assert db.execute('SELECT count(*) FROM "LiteLLM_ResourceVersion"').fetchone() == (0,)

        db.execute(INSERT, ("initial", 0, "deployed", "{}"))
        with pytest.raises(UniqueViolation):
            db.execute(INSERT, ("duplicate", 0, "deployed", "{}"))
        with pytest.raises(CheckViolation):
            db.execute(INSERT, ("empty", 1, "deployed", None))
        with pytest.raises(CheckViolation):
            db.execute(INSERT, ("unexpected", 1, "unknown", "{}"))
        with pytest.raises(CheckViolation):
            db.execute(INSERT, ("retained", 1, "tombstone", "{}"))
        db.execute(INSERT, ("removed", 1, "tombstone", None))
