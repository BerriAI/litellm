import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Final
from uuid import uuid4

import psycopg
import pytest

from tests.integration._support.database import scratch_database

REPO_ROOT: Final = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def migrated_database() -> Iterator[str]:
    with scratch_database("artifact_comments") as database_url:
        deployed: Final = subprocess.run(
            [sys.executable, "-I", "-m", "litellm.proxy.prisma_migration"],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=REPO_ROOT,
            env={**os.environ, "DATABASE_URL": database_url, "DIRECT_URL": database_url},
        )
        assert deployed.returncode == 0, deployed.stdout + deployed.stderr
        yield database_url


def test_replies_stay_with_their_artifact_and_survive_author_deletion(migrated_database: str) -> None:
    owner, reader, first, second = (uuid4().hex for _ in range(4))
    with psycopg.connect(migrated_database) as db, db.transaction(force_rollback=True):
        db.execute('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s), (%s)', (owner, reader))
        db.execute(
            'INSERT INTO "LiteLLM_ArtifactTable" (artifact_id, user_id, title) VALUES (%s, %s, %s), (%s, %s, %s)',
            (first, owner, "First", second, owner, "Second"),
        )
        insert: Final = (
            'INSERT INTO "LiteLLM_ArtifactCommentTable" (artifact_id, comment_id, parent_id, user_id, body) '
            "VALUES (%s, %s, %s, %s, %s)"
        )
        db.execute(insert, (first, "root", None, reader, "Why?"))
        with pytest.raises(psycopg.errors.ForeignKeyViolation), db.transaction():
            db.execute(insert, (second, "reply", "root", owner, "Wrong artifact"))
        db.execute(insert, (first, "reply", "root", owner, "Because"))
        db.execute('DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', (reader,))
        select: Final = (
            'SELECT comment_id, user_id FROM "LiteLLM_ArtifactCommentTable" WHERE artifact_id = %s ORDER BY comment_id'
        )
        assert db.execute(select, (first,)).fetchall() == [("reply", owner), ("root", None)]
        with pytest.raises(psycopg.errors.ForeignKeyViolation), db.transaction():
            db.execute(
                "DELETE FROM \"LiteLLM_ArtifactCommentTable\" WHERE artifact_id=%s AND comment_id='root'", (first,)
            )
        db.execute(
            "UPDATE \"LiteLLM_ArtifactCommentTable\" SET body=NULL WHERE artifact_id=%s AND comment_id='root'", (first,)
        )
        assert db.execute(select, (first,)).fetchall() == [("reply", owner), ("root", None)]
        db.execute('DELETE FROM "LiteLLM_ArtifactTable" WHERE artifact_id = %s', (first,))
        assert db.execute(select, (first,)).fetchall() == []


@pytest.mark.parametrize(
    "parent, resolved, start, end, quote",
    [
        (True, True, None, None, None),
        (True, False, 0, 3, "abc"),
        (False, False, 0, 3, None),
        (False, False, 3, 0, "abc"),
    ],
)
def test_only_roots_can_store_thread_state_and_complete_anchors(
    migrated_database: str, parent: bool, resolved: bool, start: int | None, end: int | None, quote: str | None
) -> None:
    owner, artifact = (uuid4().hex for _ in range(2))
    with psycopg.connect(migrated_database) as db, db.transaction(force_rollback=True):
        db.execute('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s)', (owner,))
        db.execute(
            'INSERT INTO "LiteLLM_ArtifactTable" (artifact_id,user_id,title) VALUES (%s,%s,%s)',
            (artifact, owner, "Test"),
        )
        insert: Final = (
            'INSERT INTO "LiteLLM_ArtifactCommentTable" '
            "(artifact_id, comment_id, parent_id, body, resolved, content_hash, quote_start, quote_end, quote) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)"
        )
        db.execute(insert, (artifact, "root", None, "Test", True, "a" * 64, 0, 3, "abc"))
        with pytest.raises(psycopg.errors.CheckViolation), db.transaction():
            db.execute(
                insert,
                (
                    artifact,
                    "bad",
                    "root" if parent else None,
                    "Test",
                    resolved,
                    "a" * 64 if start is not None else None,
                    start,
                    end,
                    quote,
                ),
            )
