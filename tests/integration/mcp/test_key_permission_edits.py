"""A key's permission row is written in the key's own transaction, so a key edit lands whole or not at all."""

import os
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import psycopg
import pytest
from integration._support.auth_accounts import LICENSED, key_hash, refused_writes
from integration._support.client import Gateway, Scenario, delete_key_if_present, eventually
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


_EDITED: Final = ("vector_stores", "agent_access_groups")


@pytest.mark.parametrize("stored", ((), _EDITED), ids=("first-row", "existing-row"))
def test_two_overlapping_edits_keep_both(gateway: Gateway, stored: tuple[str, ...]) -> None:
    with gateway.scenario() as scenario:
        granted: Final[Mapping[str, JsonValue]] = {name: ["old"] for name in stored}
        key: Final = scenario.key(**({"object_permission": granted} if stored else {}))
        edits: Final[tuple[Mapping[str, JsonValue], ...]] = tuple({name: ["new"]} for name in _EDITED)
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
        assert [permission[name] for name in _EDITED] == [["new"], ["new"]]


@pytest.mark.parametrize("route", ("update", "bulk_update"))
def test_an_edit_waits_for_a_key_held_longer_than_a_default_transaction(gateway: Gateway, route: str) -> None:
    with gateway.scenario() as scenario:
        key: Final = scenario.key(object_permission={"vector_stores": ["old"]})
        change: Final[dict[str, JsonValue]] = {"key": key, "object_permission": {"vector_stores": ["new"]}}
        body: Final[dict[str, JsonValue]] = {"keys": [change]} if route == "bulk_update" else change
        with ThreadPoolExecutor(max_workers=1) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as lock:
            assert lock.execute(_HELD, (key_hash(key),)).fetchone() is not None
            sent: Final = pool.submit(gateway.request, "POST", f"/key/{route}", body)
            eventually(_queued, lambda found: found >= 1, seconds=10)
            lock.execute("SELECT pg_sleep(7)")  # past the 5 s a transaction gets by default
            lock.commit()
            answer: Final = sent.result(timeout=30)

        assert answer.status_code == 200 and not answer.json().get("failed_updates"), answer.text
        assert _permission(key)["vector_stores"] == ["new"]


def test_a_burst_of_edits_waits_for_a_connection(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        keys: Final = tuple(scenario.key(object_permission={"vector_stores": ["old"]}) for _ in range(20))
        with ThreadPoolExecutor(max_workers=len(keys)) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as lock:
            for key in keys:
                assert lock.execute(_HELD, (key_hash(key),)).fetchone() is not None
            sent: Final = tuple(
                pool.submit(
                    gateway.request,
                    "POST",
                    "/key/update",
                    {"key": key, "object_permission": {"vector_stores": ["new"]}},
                )
                for key in keys
            )
            eventually(_queued, lambda found: found >= 2, seconds=10)  # the proxy's two connections are taken
            lock.execute("SELECT pg_sleep(4)")  # past the 2 s a transaction waits for a connection by default
            lock.commit()
            answers: Final = tuple(one.result(timeout=30) for one in sent)

        assert [answer.status_code for answer in answers] == [200] * len(keys), [a.text for a in answers][:3]
        assert [_permission(key)["vector_stores"] for key in keys] == [["new"]] * len(keys)


_ANY_PERMISSION_WITH: Final = 'SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE %s = ANY(vector_stores)'
_GONE: Final = "Key not found. It may have just been rotated."


def _key_that_goes(scenario: Scenario, fields: Mapping[str, JsonValue]) -> str:
    """A key the test itself regenerates or deletes, so cleanup only removes it if it is still there."""
    key: Final = str(scenario.gateway.post("/key/generate", dict(fields))["key"])
    scenario.cleanups.callback(delete_key_if_present, scenario.gateway, key)
    return key


@LICENSED
@pytest.mark.parametrize("route", ("update", "bulk_update"))
def test_an_edit_that_finds_its_key_regenerated_saves_nothing(gateway: Gateway, route: str) -> None:
    with gateway.scenario() as scenario:
        key: Final = _key_that_goes(scenario, {"object_permission": {"vector_stores": ["old"]}, "rpm_limit": 10})
        other: Final = scenario.key(object_permission={"vector_stores": ["old"]})
        change: Final[dict[str, JsonValue]] = {
            "key": key,
            "object_permission": {"vector_stores": ["edited"]},
            "rpm_limit": 99,
        }
        beside: Final[dict[str, JsonValue]] = {"key": other, "object_permission": {"vector_stores": ["edited"]}}
        body: Final[dict[str, JsonValue]] = {"keys": [change, beside]} if route == "bulk_update" else change
        with ThreadPoolExecutor(max_workers=2) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as lock:
            assert lock.execute(_HELD, (key_hash(key),)).fetchone() is not None
            regenerate: Final = pool.submit(
                gateway.request,
                "POST",
                "/key/regenerate",
                {"key": key, "object_permission": {"vector_stores": ["regenerated"]}},
            )
            eventually(_queued, lambda found: found >= 1, seconds=10)
            edit: Final = pool.submit(gateway.request, "POST", f"/key/{route}", body)
            eventually(_queued, lambda found: found >= 2, seconds=10)
            lock.commit()
            regenerated: Final = regenerate.result(timeout=30)
            answer: Final = edit.result(timeout=30)

        assert regenerated.status_code == 200, regenerated.text
        new_key: Final = str(regenerated.json()["key"])
        scenario.cleanups.callback(delete_key_if_present, gateway, new_key)
        if route == "bulk_update":
            assert answer.status_code == 200, answer.text
            (failed,) = answer.json()["failed_updates"]
            assert failed["key"] == key and _GONE in failed["failed_reason"], answer.text
            assert _permission(other)["vector_stores"] == ["edited"]
        else:
            assert answer.status_code == 404 and _GONE in answer.text, answer.text
        assert _permission(new_key)["vector_stores"] == ["regenerated"]
        assert read_rows(
            'SELECT rpm_limit FROM "LiteLLM_VerificationToken" WHERE token = %s', (key_hash(new_key),)
        ) == [{"rpm_limit": 10}]


@pytest.mark.parametrize("stored", (False, True), ids=("first-row", "existing-row"))
def test_an_edit_that_finds_its_key_deleted_saves_nothing(gateway: Gateway, stored: bool) -> None:
    with gateway.scenario() as scenario:
        granted: Final[Mapping[str, JsonValue]] = {"object_permission": {"vector_stores": ["old"]}} if stored else {}
        key: Final = _key_that_goes(scenario, granted)
        marker: Final = f"edited-{uuid.uuid4().hex}"
        change: Final[dict[str, JsonValue]] = {"key": key, "object_permission": {"vector_stores": [marker]}}
        with ThreadPoolExecutor(max_workers=2) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as lock:
            assert lock.execute(_HELD, (key_hash(key),)).fetchone() is not None
            delete: Final = pool.submit(gateway.request, "POST", "/key/delete", {"keys": [key]})
            eventually(_queued, lambda found: found >= 1, seconds=10)
            edit: Final = pool.submit(gateway.request, "POST", "/key/update", change)
            eventually(_queued, lambda found: found >= 2, seconds=10)
            lock.commit()
            deleted: Final = delete.result(timeout=30)
            answer: Final = edit.result(timeout=30)

        assert deleted.status_code == 200, deleted.text
        assert answer.status_code == 404 and _GONE in answer.text, answer.text
        assert read_rows(_ANY_PERMISSION_WITH, (marker,)) == []
