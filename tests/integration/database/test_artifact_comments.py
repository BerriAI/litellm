import os
from typing import Final
from uuid import uuid4

import psycopg
import pytest


def test_replies_stay_with_their_artifact_and_survive_author_deletion() -> None:
    owner, reader, first, second = (uuid4().hex for _ in range(4))
    with psycopg.connect(os.environ["DATABASE_URL"]) as db, db.transaction(force_rollback=True):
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
        db.execute('DELETE FROM "LiteLLM_ArtifactTable" WHERE artifact_id = %s', (first,))
        assert db.execute(select, (first,)).fetchall() == []
