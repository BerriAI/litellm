"""A proxy of its own, and the holders and servers its MCP account contracts act on."""

import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from typing import Final

import psycopg
import pytest
from psycopg import sql

LICENSE_REASON: Final = "needs an enterprise license: set LITELLM_LICENSE"
LICENSE: Final = os.environ.get("LITELLM_LICENSE")
LICENSED: Final = pytest.mark.skipif(not LICENSE, reason=LICENSE_REASON)
def key_hash(key: str) -> str:
    return sha256(key.encode()).hexdigest()


@contextmanager
def refused_writes(table: str, condition: sql.Composable, *, at_commit: bool = False) -> Iterator[None]:
    """Postgres itself refuses every insert or update of ``table`` that matches, at the statement or at commit."""
    name: Final = sql.Identifier(f"refuse_{uuid.uuid4().hex}")
    target: Final = sql.Identifier(table)
    timing: Final = sql.SQL("DEFERRED" if at_commit else "IMMEDIATE")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(
            sql.SQL(
                "CREATE FUNCTION {}() RETURNS trigger LANGUAGE plpgsql AS "
                "$$ BEGIN RAISE EXCEPTION 'injected write failure'; END $$"
            ).format(name)
        )
        admin.execute(
            sql.SQL(
                "CREATE CONSTRAINT TRIGGER {} AFTER INSERT OR UPDATE ON {} DEFERRABLE INITIALLY {} "
                "FOR EACH ROW WHEN ({}) EXECUTE FUNCTION {}()"
            ).format(name, target, timing, condition, name)
        )
        try:
            yield
        finally:
            admin.execute(sql.SQL("DROP TRIGGER {} ON {}").format(name, target))
            admin.execute(sql.SQL("DROP FUNCTION {}()").format(name))
