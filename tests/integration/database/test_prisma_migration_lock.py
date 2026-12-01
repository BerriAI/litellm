import os
from pathlib import Path
from typing import Final

import psycopg
import pytest
from litellm_proxy_extras import sql_migrations

from tests.integration._support.database import scratch_database

PRISMA_ADVISORY_LOCK_KEY: Final = 72707369
MIGRATION_LOCK_KEY: Final = int.from_bytes(b"llm_mig2", "big")

pytestmark = pytest.mark.skipif("DATABASE_URL" not in os.environ, reason="needs a live Postgres")


def test_sql_migrations_wait_for_a_prisma_deploy_but_can_run_alongside_other_proxy_maintenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_MIGRATION_LOCK_TIMEOUT", "1")
    migration: Final = tmp_path / "001_init"
    migration.mkdir()
    (migration / "migration.sql").write_text("CREATE TABLE events (id integer);", encoding="utf-8")
    with scratch_database() as database_url, psycopg.connect(database_url, autocommit=True) as peer:
        peer.execute("SELECT pg_advisory_lock(%s)", (PRISMA_ADVISORY_LOCK_KEY,))
        with pytest.raises(RuntimeError, match=r"(?i)timed out"):
            sql_migrations.deploy(database_url, tmp_path, 60)
        assert peer.execute("SELECT to_regclass('events'), to_regclass('_prisma_migrations')").fetchone() == (
            None,
            None,
        )
        peer.execute("SELECT pg_advisory_unlock(%s)", (PRISMA_ADVISORY_LOCK_KEY,))

        peer.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
        assert sql_migrations.deploy(database_url, tmp_path, 60) == 1
        assert peer.execute("SELECT pg_try_advisory_lock(%s)", (PRISMA_ADVISORY_LOCK_KEY,)).fetchone() == (True,)
        assert peer.execute(
            "SELECT migration_name FROM _prisma_migrations WHERE finished_at IS NOT NULL"
        ).fetchall() == [(migration.name,)]
