"""A key's permission row is written in the key's own transaction, so a key edit lands whole or not at all."""

import os
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import psycopg
import pytest
from integration._support.auth_accounts import LICENSED, key_hash, refused_writes
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from psycopg import sql
from pydantic import JsonValue

_QUEUED: Final = (
    "SELECT count(*) FROM pg_stat_activity "
    "WHERE datname = current_database() AND cardinality(pg_blocking_pids(pid)) > 0"
)
_HELD: Final = 'SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE'
_PERMISSION: Final = (
    "SELECT p.object_permission_id, p.vector_stores, p.agent_access_groups "
    'FROM "LiteLLM_VerificationToken" k JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) '
    "WHERE k.token = %s"
)


def _permission(key: str) -> Mapping[str, JsonValue]:
    (row,) = read_rows(_PERMISSION, (key_hash(key),))
    return row


@pytest.mark.parametrize("route", ("update", "bulk_update", pytest.param("regenerate", marks=LICENSED)))
def test_a_failed_key_write_leaves_the_permission(gateway: Gateway, route: str) -> None:
    with gateway.scenario() as scenario:
        alias: Final = f"atomic-{uuid.uuid4().hex}"
        key: Final = scenario.key(key_alias=alias, object_permission={"vector_stores": ["kept"]})
        before: Final = _permission(key)
        assert before["vector_stores"] == ["kept"]
        change: Final[Mapping[str, JsonValue]] = {"object_permission": {"vector_stores": ["changed"]}}
        refused: Final = sql.SQL("NEW.key_alias = {}").format(sql.Literal(alias))

        with refused_writes("LiteLLM_VerificationToken", refused):
            if route == "bulk_update":
                response = gateway.request("POST", "/key/bulk_update", {"keys": [{"key": key, **change}]})
                assert response.status_code == 200 and response.json()["failed_updates"], response.text
            else:
                response = gateway.request("POST", f"/key/{route}", {"key": key, **change})
                assert response.status_code >= 400, response.text

        assert _permission(key) == before


def _queued() -> int:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as observer:
        found: Final = observer.execute(_QUEUED).fetchone()
    return 0 if found is None else found[0]


def test_two_first_edits_share_one_row(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        key: Final = scenario.key()
        edits: Final[tuple[Mapping[str, JsonValue], ...]] = (
            {"vector_stores": ["vs"]},
            {"agent_access_groups": ["group"]},
        )
        with ThreadPoolExecutor(max_workers=2) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as lock:
            assert lock.execute(_HELD, (key_hash(key),)).fetchone() is not None
            sent: Final = []
            for waiting, permission in enumerate(edits, start=1):
                sent.append(
                    pool.submit(gateway.request, "POST", "/key/update", {"key": key, "object_permission": permission})
                )
                eventually(_queued, lambda found, needed=waiting: found >= needed, seconds=10)
            lock.commit()
            answers: Final = tuple(one.result(timeout=30) for one in sent)

        assert [answer.status_code for answer in answers] == [200, 200], answers
        permission: Final = _permission(key)
        assert permission["vector_stores"] == ["vs"]
        assert permission["agent_access_groups"] == ["group"]
