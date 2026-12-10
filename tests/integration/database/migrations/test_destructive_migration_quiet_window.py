"""The heartbeat and census SQL that decide when a destructive migration may run, on real Postgres."""

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Final
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql

from litellm.proxy.db.destructive_migrations import CENSUS_SQL
from litellm.proxy.db.proxy_worker_heartbeat import BEAT_SQL, DEREGISTER_SQL

_MIGRATIONS: Final = Path(__file__).parents[4] / "litellm/proxy-extras/litellm_proxy_extras/migrations"
_HEARTBEAT_MIGRATIONS: Final = (
    "20260814000000_add_proxy_worker_heartbeat",
    "20261209000000_add_heartbeat_newest_migration",
    "20261210200000_restart_quiet_window_on_worker_registration",
)
_THIS_BUILD: Final = "20261210200000_this_build"
_QUIET_SECONDS: Final = 3600
_LIVENESS_SECONDS: Final = 180
_PREVIOUS_RELEASE_BEAT: Final = """
INSERT INTO "LiteLLM_ProxyWorkerHeartbeat" (worker_id, hostname, last_heartbeat_at) VALUES ($1, 'host', NOW())
ON CONFLICT (worker_id) DO UPDATE SET last_heartbeat_at = NOW()
"""
_AGE_QUIET_WINDOW: Final = """
UPDATE "LiteLLM_ProxyWorkerHeartbeat"
SET newest_migration_stable_since = newest_migration_stable_since - make_interval(secs => $1::int)
"""

Connection = psycopg.Connection[tuple[object, ...]]


def _connect(schema: str) -> Connection:
    opened: Final = psycopg.connect(
        os.environ["DATABASE_URL"].split("?")[0], autocommit=True, cursor_factory=psycopg.RawCursor
    )
    opened.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
    return opened


@pytest.fixture
def schema() -> Iterator[str]:
    name: Final = f"quiet_window_{uuid4().hex}"
    with psycopg.connect(os.environ["DATABASE_URL"].split("?")[0], autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(name)))
        try:
            with _connect(name) as migrating:
                for migration in _HEARTBEAT_MIGRATIONS:
                    migrating.execute((_MIGRATIONS / migration / "migration.sql").read_bytes())
            yield name
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(name)))


@pytest.fixture
def connection(schema: str) -> Iterator[Connection]:
    with _connect(schema) as opened:
        yield opened


def _beat(connection: Connection, worker_id: str, newest_migration: str | None = _THIS_BUILD) -> None:
    connection.execute(BEAT_SQL, (worker_id, "host", newest_migration, _LIVENESS_SECONDS))


def _age_quiet_window(connection: Connection, seconds: int) -> None:
    connection.execute(_AGE_QUIET_WINDOW, (seconds,))


def _census(connection: Connection) -> dict[str, object]:
    row: Final = connection.execute(CENSUS_SQL, (_THIS_BUILD, _QUIET_SECONDS, _LIVENESS_SECONDS)).fetchone()
    assert row is not None
    return dict(zip(("other_workers", "unsettled_workers", "same_workers"), row))


def _settled_fleet_of_one(connection: Connection) -> None:
    _beat(connection, "settled")
    _age_quiet_window(connection, _QUIET_SECONDS + 5)
    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 0, "same_workers": 1}


def test_a_worker_is_unsettled_until_the_quiet_window_has_passed(connection: Connection):
    _beat(connection, "fresh")
    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 1, "same_workers": 1}

    _age_quiet_window(connection, _QUIET_SECONDS - 5)
    _beat(connection, "fresh")
    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 1, "same_workers": 1}

    _age_quiet_window(connection, 10)
    _beat(connection, "fresh")
    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 0, "same_workers": 1}


def test_a_live_worker_of_the_previous_release_is_counted_as_another_version(connection: Connection):
    _settled_fleet_of_one(connection)

    connection.execute(_PREVIOUS_RELEASE_BEAT, ("previous",))

    assert _census(connection) == {"other_workers": 1, "unsettled_workers": 1, "same_workers": 1}


@pytest.mark.parametrize(
    "register_other_version",
    [
        lambda connection: connection.execute(_PREVIOUS_RELEASE_BEAT, ("other",)),
        lambda connection: _beat(connection, "other", "20261203000001_another_build"),
    ],
    ids=["previous_release_without_the_column", "build_that_ships_another_newest_migration"],
)
def test_a_worker_of_another_version_that_comes_and_goes_between_two_beats_restarts_the_quiet_window(
    connection: Connection, register_other_version
):
    _settled_fleet_of_one(connection)

    register_other_version(connection)
    connection.execute(DEREGISTER_SQL, ("other",))
    _beat(connection, "settled")

    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 1, "same_workers": 1}


def test_a_worker_that_saw_another_version_settles_a_full_quiet_window_after_it_left(connection: Connection):
    _settled_fleet_of_one(connection)
    connection.execute(_PREVIOUS_RELEASE_BEAT, ("previous",))
    _beat(connection, "settled")
    connection.execute(DEREGISTER_SQL, ("previous",))

    _age_quiet_window(connection, _QUIET_SECONDS - 5)
    _beat(connection, "settled")
    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 1, "same_workers": 1}

    _age_quiet_window(connection, 10)
    _beat(connection, "settled")
    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 0, "same_workers": 1}


def test_a_worker_of_the_same_version_joining_a_settled_fleet_does_not_restart_the_quiet_window(
    connection: Connection,
):
    _settled_fleet_of_one(connection)

    _beat(connection, "joiner")

    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 0, "same_workers": 2}


def test_a_joiner_that_registers_beside_another_version_keeps_the_fleet_waiting(connection: Connection):
    _settled_fleet_of_one(connection)
    connection.execute(_PREVIOUS_RELEASE_BEAT, ("previous",))

    _beat(connection, "joiner")
    connection.execute(DEREGISTER_SQL, ("previous",))

    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 2, "same_workers": 2}


def test_a_joiner_does_not_inherit_the_quiet_window_of_a_worker_that_stopped_beating(connection: Connection):
    _settled_fleet_of_one(connection)
    connection.execute(
        'UPDATE "LiteLLM_ProxyWorkerHeartbeat" SET last_heartbeat_at = NOW() - make_interval(secs => $1::int)',
        (_LIVENESS_SECONDS + 1,),
    )

    _beat(connection, "joiner")

    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 1, "same_workers": 1}


def test_a_joiner_that_has_not_committed_is_still_restarted_by_another_version_registering(
    connection: Connection, schema: str
):
    _settled_fleet_of_one(connection)

    with _connect(schema) as joining, _connect(schema) as other, ThreadPoolExecutor(max_workers=1) as background:
        with joining.transaction():
            _beat(joining, "joiner")
            registering: Final = background.submit(other.execute, _PREVIOUS_RELEASE_BEAT, ("previous",))
            _ = wait((registering,), timeout=0.5)
        registering.result(timeout=10)
    connection.execute(DEREGISTER_SQL, ("previous",))

    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 2, "same_workers": 2}


def test_a_joiner_that_registers_while_another_version_is_registering_does_not_inherit_the_old_quiet_window(
    connection: Connection, schema: str
):
    _settled_fleet_of_one(connection)

    with _connect(schema) as joining, _connect(schema) as other, ThreadPoolExecutor(max_workers=1) as background:
        with other.transaction():
            other.execute(_PREVIOUS_RELEASE_BEAT, ("previous",))
            registering: Final = background.submit(_beat, joining, "joiner")
            _ = wait((registering,), timeout=0.5)
        registering.result(timeout=10)
    connection.execute(DEREGISTER_SQL, ("previous",))

    assert _census(connection) == {"other_workers": 0, "unsettled_workers": 2, "same_workers": 2}


def test_no_worker_can_register_while_the_final_check_holds_the_heartbeat_table(connection: Connection, schema: str):
    _settled_fleet_of_one(connection)

    with _connect(schema) as final_check, final_check.transaction():
        final_check.execute('LOCK TABLE "LiteLLM_ProxyWorkerHeartbeat" IN SHARE ROW EXCLUSIVE MODE')
        connection.execute("SET lock_timeout = '200ms'")
        with pytest.raises(psycopg.errors.LockNotAvailable):
            connection.execute(_PREVIOUS_RELEASE_BEAT, ("late",))
        assert _census(final_check) == {"other_workers": 0, "unsettled_workers": 0, "same_workers": 1}
