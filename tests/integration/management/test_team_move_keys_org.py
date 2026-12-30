from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from typing import Final
from uuid import uuid4

import httpx
import psycopg
import pytest
from psycopg import sql
from pydantic import JsonValue

from tests.integration._support.client import (
    Gateway,
    Scenario,
    delete_key_if_present,
    eventually,
    string_value,
)
from tests.integration._support.database import write_rows

_KEY_CACHE_OUTLIVES_SECONDS: Final = 45
_LARGE_TEAM_KEYS: Final = 30_000


def _stored_organization(gateway: Gateway, key: str) -> JsonValue:
    rows: Final = gateway.rows(
        'SELECT organization_id FROM "LiteLLM_VerificationToken" WHERE token = %s',
        (sha256(key.encode()).hexdigest(),),
    )
    assert len(rows) == 1, rows
    return rows[0]["organization_id"]


def _team_organization(gateway: Gateway, team: str) -> JsonValue:
    rows: Final = gateway.rows('SELECT organization_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team,))
    assert len(rows) == 1, rows
    return rows[0]["organization_id"]


def _keys_with_and_without_the_organization(scenario: Scenario, team: str, organization: str) -> tuple[str, str]:
    """`/key/generate` stores the organization the team has at that moment, so a key made before the team joined
    one stores none."""
    without: Final = scenario.key(team_id=team)
    scenario.gateway.post("/team/update", {"team_id": team, "organization_id": organization})
    storing: Final = scenario.key(team_id=team)
    assert (_stored_organization(scenario.gateway, storing), _stored_organization(scenario.gateway, without)) == (
        organization,
        None,
    )
    return storing, without


def _served_request(proxy: Gateway, model: str, key: str) -> str:
    return string_value(proxy.chat(model, key=key)["id"])


def _charged_organization(gateway: Gateway, request_id: str) -> JsonValue:
    rows: Final = eventually(
        lambda: gateway.rows(
            'SELECT organization_id FROM "LiteLLM_SpendLogs" WHERE request_id = %s',
            (request_id,),
        ),
        lambda found: len(found) == 1,
        seconds=70,
    )
    return rows[0]["organization_id"]


@pytest.mark.parametrize(
    "stores_organization",
    (
        pytest.param(True, id="key-storing-the-organization"),
        pytest.param(False, id="key-storing-no-organization"),
    ),
)
def test_requests_follow_a_team_to_its_new_organization(
    gateway: Gateway, peer: Gateway, stores_organization: bool
) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        team: Final = scenario.team()
        storing, without = _keys_with_and_without_the_organization(scenario, team, old)
        key: Final = storing if stores_organization else without
        before: Final = tuple(_served_request(proxy, model, key) for proxy in (gateway, peer))

        gateway.post("/team/update", {"team_id": team, "organization_id": new})

        after: Final = tuple(
            eventually(
                lambda proxy=proxy: _charged_organization(gateway, _served_request(proxy, model, key)),
                lambda organization: organization == new,
                seconds=_KEY_CACHE_OUTLIVES_SECONDS,
                return_last_on_timeout=True,
            )
            for proxy in (gateway, peer)
        )

        assert after == (new, new)
        assert _team_organization(gateway, team) == new
        assert _stored_organization(gateway, key) == (new if stores_organization else None)
        assert tuple(_charged_organization(gateway, request) for request in before) == (old, old)


@pytest.mark.parametrize("cleared", (pytest.param(None, id="null"), pytest.param("", id="empty-string")))
def test_keys_leave_the_organization_with_a_team_that_is_taken_out_of_it(
    gateway: Gateway, peer: Gateway, cleared: str | None
) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        old: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        key: Final = scenario.key(team_id=team)
        outside_any_organization: Final = _charged_organization(
            gateway, _served_request(gateway, model, scenario.key())
        )
        for proxy in (gateway, peer):
            _served_request(proxy, model, key)

        gateway.post("/team/update", {"team_id": team, "organization_id": cleared})

        assert _team_organization(gateway, team) is None
        assert _stored_organization(gateway, key) is None
        after: Final = tuple(
            eventually(
                lambda proxy=proxy: _charged_organization(gateway, _served_request(proxy, model, key)),
                lambda organization: organization == outside_any_organization,
                seconds=_KEY_CACHE_OUTLIVES_SECONDS,
                return_last_on_timeout=True,
            )
            for proxy in (gateway, peer)
        )
        assert outside_any_organization != old
        assert after == (outside_any_organization, outside_any_organization)


def test_only_the_teams_keys_that_store_its_old_organization_move(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        unrelated: Final = scenario.organization()
        team: Final = scenario.team()
        other_team: Final = scenario.team(organization_id=old)
        matching, without_organization = _keys_with_and_without_the_organization(scenario, team, old)
        blocked: Final = scenario.key(team_id=team)
        gateway.post("/key/block", {"key": blocked})
        in_unrelated_organization: Final = scenario.key(team_id=team)
        gateway.post("/key/update", {"key": in_unrelated_organization, "organization_id": unrelated})
        of_another_team: Final = scenario.key(team_id=other_team)
        of_no_team: Final = scenario.key(organization_id=old)

        gateway.post("/team/update", {"team_id": team, "organization_id": new})

        assert {
            "matching": _stored_organization(gateway, matching),
            "blocked": _stored_organization(gateway, blocked),
            "without organization": _stored_organization(gateway, without_organization),
            "in unrelated organization": _stored_organization(gateway, in_unrelated_organization),
            "of another team": _stored_organization(gateway, of_another_team),
            "of no team": _stored_organization(gateway, of_no_team),
        } == {
            "matching": new,
            "blocked": new,
            "without organization": None,
            "in unrelated organization": unrelated,
            "of another team": old,
            "of no team": old,
        }


@pytest.mark.parametrize("resent_organization", (pytest.param(True, id="resent"), pytest.param(False, id="left-out")))
def test_an_update_that_keeps_the_organization_leaves_the_keys_alone(
    gateway: Gateway, resent_organization: bool
) -> None:
    with gateway.scenario() as scenario:
        current: Final = scenario.organization()
        team: Final = scenario.team()
        keys: Final = _keys_with_and_without_the_organization(scenario, team, current)

        gateway.post(
            "/team/update",
            {"team_id": team, "tpm_limit": 1000, **({"organization_id": current} if resent_organization else {})},
        )

        assert _team_organization(gateway, team) == current
        assert tuple(_stored_organization(gateway, key) for key in keys) == (current, None)


@contextmanager
def _keys_cannot_join(organization: str) -> Iterator[None]:
    name: Final = f"refuse_{uuid4().hex}"
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(
            sql.SQL(
                "CREATE FUNCTION {}() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
                "IF NEW.organization_id = {} THEN RAISE EXCEPTION 'injected key write failure'; END IF; "
                "RETURN NEW; END $$"
            ).format(sql.Identifier(name), sql.Literal(organization))
        )
        admin.execute(
            sql.SQL(
                'CREATE TRIGGER {} BEFORE UPDATE ON "LiteLLM_VerificationToken" FOR EACH ROW EXECUTE FUNCTION {}()'
            ).format(sql.Identifier(name), sql.Identifier(name))
        )
        try:
            yield
        finally:
            admin.execute(sql.SQL('DROP TRIGGER {} ON "LiteLLM_VerificationToken"').format(sql.Identifier(name)))
            admin.execute(sql.SQL("DROP FUNCTION {}()").format(sql.Identifier(name)))


def test_a_failed_key_write_leaves_the_team_in_its_organization_and_a_retry_moves_both(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        key: Final = scenario.key(team_id=team)

        with _keys_cannot_join(new):
            refused: Final = gateway.request("POST", "/team/update", {"team_id": team, "organization_id": new})

        assert refused.status_code == 500, refused.text
        assert (_team_organization(gateway, team), _stored_organization(gateway, key)) == (old, old)

        gateway.post("/team/update", {"team_id": team, "organization_id": new})
        assert (_team_organization(gateway, team), _stored_organization(gateway, key)) == (new, new)


def _updates_waiting_on_a_lock(gateway: Gateway) -> int:
    return len(
        gateway.rows(
            "SELECT pid::text FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'",
            (),
        )
    )


@contextmanager
def _team_row_held(team: str) -> Iterator[Callable[[str], None]]:
    with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = %s FOR UPDATE', (team,))
        yield lambda organization: _release_with(holder, team, organization)
        holder.rollback()


def _release_with(holder: psycopg.Connection[tuple[object, ...]], team: str, organization: str) -> None:
    holder.execute('UPDATE "LiteLLM_TeamTable" SET organization_id = %s WHERE team_id = %s', (organization, team))
    holder.commit()


def _move(proxy: Gateway, team: str, organization: str | None, key: str | None = None) -> httpx.Response:
    return proxy.request("POST", "/team/update", {"team_id": team, "organization_id": organization}, key=key)


def test_concurrent_moves_leave_the_keys_with_the_team(gateway: Gateway, peer: Gateway) -> None:
    with gateway.scenario() as scenario, ThreadPoolExecutor(2) as pool:
        old: Final = scenario.organization()
        destinations: Final = (scenario.organization(), scenario.organization())
        team: Final = scenario.team(organization_id=old)
        key: Final = scenario.key(team_id=team)

        with _team_row_held(team):
            moves: Final[tuple[Future[httpx.Response], ...]] = tuple(
                pool.submit(_move, proxy, team, destination)
                for proxy, destination in zip((gateway, peer), destinations, strict=True)
            )
            eventually(lambda: _updates_waiting_on_a_lock(gateway), lambda waiting: waiting == 2)

        assert tuple(move.result().status_code for move in moves) == (200, 200)
        final: Final = _team_organization(gateway, team)
        assert final in destinations
        assert _stored_organization(gateway, key) == final


def test_a_key_rotated_while_the_move_waits_for_it_still_moves(gateway: Gateway) -> None:
    with gateway.scenario() as scenario, ThreadPoolExecutor(1) as pool:
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        key: Final = scenario.key(team_id=team)
        rotated: Final = f"sk-{uuid4().hex}"

        with psycopg.connect(os.environ["DATABASE_URL"]) as rotation:
            rotation.execute(
                'UPDATE "LiteLLM_VerificationToken" SET token = %s WHERE token = %s',
                (sha256(rotated.encode()).hexdigest(), sha256(key.encode()).hexdigest()),
            )
            move: Final = pool.submit(_move, gateway, team, new)
            eventually(lambda: _updates_waiting_on_a_lock(gateway), lambda waiting: waiting == 1)
            rotation.commit()
        scenario.cleanups.callback(
            write_rows,
            'UPDATE "LiteLLM_VerificationToken" SET token = %s WHERE token = %s',
            (sha256(key.encode()).hexdigest(), sha256(rotated.encode()).hexdigest()),
        )

        assert move.result().status_code == 200, move.result().text
        assert _stored_organization(gateway, rotated) == new


@contextmanager
def _committed_move(
    gateway: Gateway, pool: ThreadPoolExecutor, team: str, organization: str | None
) -> Iterator[Future[httpx.Response]]:
    """A move whose transaction has committed, which the team's advisory lock keeps from going on and answering."""
    with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        holder.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (team,))
        move: Final = pool.submit(_move, gateway, team, organization)
        eventually(lambda: _team_organization(gateway, team), lambda current: current == organization)
        yield move


def _store_organization(organization: str, *keys: str) -> None:
    for key in keys:
        write_rows(
            'UPDATE "LiteLLM_VerificationToken" SET organization_id = %s WHERE token = %s',
            (organization, sha256(key.encode()).hexdigest()),
        )


@pytest.mark.parametrize("joins", (pytest.param(True, id="another-organization"), pytest.param(False, id="none")))
def test_a_key_created_while_its_team_moves_follows_the_team(gateway: Gateway, peer: Gateway, joins: bool) -> None:
    """Storing a key references the organization read from its team, so it waits for whoever holds that row."""
    with gateway.scenario() as scenario, ThreadPoolExecutor(2) as pool:
        model: Final = scenario.model()
        old: Final = scenario.organization()
        new: Final = scenario.organization() if joins else None
        team: Final = scenario.team(organization_id=old)
        charged_after_the_move: Final = (
            new if joins else _charged_organization(gateway, _served_request(gateway, model, scenario.key()))
        )

        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            holder.execute('SELECT 1 FROM "LiteLLM_OrganizationTable" WHERE organization_id = %s FOR UPDATE', (old,))
            creation: Final = pool.submit(scenario.key, team_id=team)
            eventually(lambda: _updates_waiting_on_a_lock(gateway), lambda waiting: waiting == 1)
            with _committed_move(gateway, pool, team, new) as move:
                holder.rollback()
                key: Final = creation.result()
                assert _stored_organization(gateway, key) == old
                for proxy in (gateway, peer):
                    _served_request(proxy, model, key)
                assert not move.done()

        assert move.result().status_code == 200, move.result().text
        assert _stored_organization(gateway, key) == new
        after: Final = tuple(
            eventually(
                lambda proxy=proxy: _charged_organization(gateway, _served_request(proxy, model, key)),
                lambda organization: organization == charged_after_the_move,
                seconds=_KEY_CACHE_OUTLIVES_SECONDS,
                return_last_on_timeout=True,
            )
            for proxy in (gateway, peer)
        )
        assert after == (charged_after_the_move, charged_after_the_move)


def test_keys_created_during_a_move_stay_when_the_team_has_moved_back(gateway: Gateway) -> None:
    """The move waits for its destination here, and may hold neither the team nor the key while it does."""
    with gateway.scenario() as scenario, ThreadPoolExecutor(1) as pool:
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        key: Final = scenario.key(team_id=team)

        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            with _committed_move(gateway, pool, team, new) as move:
                _store_organization(old, key)
                holder.execute(
                    'SELECT 1 FROM "LiteLLM_OrganizationTable" WHERE organization_id = %s FOR UPDATE', (new,)
                )
            eventually(lambda: _updates_waiting_on_a_lock(gateway), lambda waiting: waiting == 1)
            holder.execute('SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = %s FOR UPDATE NOWAIT', (team,))
            holder.execute('SELECT 1 FROM "LiteLLM_VerificationToken" WHERE team_id = %s FOR UPDATE NOWAIT', (team,))
            _release_with(holder, team, old)

        assert move.result().status_code == 200, move.result().text
        assert (_team_organization(gateway, team), _stored_organization(gateway, key)) == (old, old)


def test_a_move_waiting_for_its_destination_holds_no_team_or_key_locks(gateway: Gateway) -> None:
    """The budget reset locks organizations before keys, so a move that held keys while waiting for the
    organization would deadlock with it."""
    with gateway.scenario() as scenario, ThreadPoolExecutor(1) as pool:
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        key: Final = scenario.key(team_id=team)

        with psycopg.connect(os.environ["DATABASE_URL"]) as reset:
            reset.execute('SELECT 1 FROM "LiteLLM_OrganizationTable" WHERE organization_id = %s FOR UPDATE', (new,))
            move: Final = pool.submit(_move, gateway, team, new)
            eventually(lambda: _updates_waiting_on_a_lock(gateway), lambda waiting: waiting == 1)
            reset.execute('SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = %s FOR UPDATE NOWAIT', (team,))
            reset.execute('SELECT 1 FROM "LiteLLM_VerificationToken" WHERE team_id = %s FOR UPDATE NOWAIT', (team,))
            reset.rollback()

        assert move.result().status_code == 200, move.result().text
        assert (_team_organization(gateway, team), _stored_organization(gateway, key)) == (new, new)


@pytest.mark.parametrize(
    "created_during_the_move", (pytest.param(False, id="existing-keys"), pytest.param(True, id="late-keys"))
)
def test_a_move_locks_keys_in_the_order_spend_writes_lock_them(gateway: Gateway, created_during_the_move: bool) -> None:
    """Spend writes lock keys in token order. The key with the later token is created first, so that an update left
    to its own order would lock it first and deadlock with a spend write that holds the other one."""
    with gateway.scenario() as scenario, ThreadPoolExecutor(1) as pool:
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        earlier, later = sorted(
            (f"sk-{uuid4().hex}" for _ in range(2)), key=lambda key: sha256(key.encode()).hexdigest()
        )
        keys: Final = tuple(scenario.key(team_id=team, key=key) for key in (later, earlier))
        lock_key: Final = 'SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE NOWAIT'

        with psycopg.connect(os.environ["DATABASE_URL"]) as spend_write:
            if created_during_the_move:
                with _committed_move(gateway, pool, team, new) as late_move:
                    _store_organization(old, *keys)
                    spend_write.execute(lock_key, (sha256(earlier.encode()).hexdigest(),))
            else:
                spend_write.execute(lock_key, (sha256(earlier.encode()).hexdigest(),))
            move: Final = late_move if created_during_the_move else pool.submit(_move, gateway, team, new)
            eventually(lambda: _updates_waiting_on_a_lock(gateway), lambda waiting: waiting == 1)
            spend_write.execute(lock_key, (sha256(later.encode()).hexdigest(),))
            spend_write.rollback()

        assert move.result().status_code == 200, move.result().text
        assert tuple(_stored_organization(gateway, key) for key in keys) == (new, new)


def _seed_keys(team: str, organization: str, count: int) -> None:
    write_rows(
        'INSERT INTO "LiteLLM_VerificationToken" (token, team_id, organization_id) '
        "SELECT encode(sha256(convert_to(%s || '-' || number, 'UTF8')), 'hex'), %s, %s "
        "FROM generate_series(1, %s::int) AS number",
        (team, team, organization, str(count)),
    )


def test_moving_a_large_team_does_not_delay_blocking_another_teams_key(gateway: Gateway, peer: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        large_team: Final = scenario.team(organization_id=old)
        scenario.cleanups.callback(
            write_rows, 'DELETE FROM "LiteLLM_VerificationToken" WHERE team_id = %s', (large_team,)
        )
        _seed_keys(large_team, old, _LARGE_TEAM_KEYS)
        blocked: Final = scenario.key(team_id=scenario.team())
        for proxy in (gateway, peer):
            _served_request(proxy, model, blocked)

        moved: Final = gateway.client.post(
            "/team/update",
            json={"team_id": large_team, "organization_id": new},
            headers={"Authorization": f"Bearer {gateway.key}"},
            timeout=60,
        )
        assert moved.status_code == 200, moved.text
        gateway.post("/key/block", {"key": blocked})

        eventually(
            lambda: peer.request("GET", "/v1/models", key=blocked).status_code,
            lambda status: status == 401,
            seconds=5,
        )


def test_a_rotated_key_follows_the_team_while_its_old_secret_still_works(gateway: Gateway, peer: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        previous: Final = string_value(gateway.post("/key/generate", {"team_id": team})["key"])
        scenario.cleanups.callback(delete_key_if_present, gateway, previous)
        current: Final = string_value(gateway.post(f"/key/{previous}/regenerate", {"grace_period": "1h"})["key"])
        scenario.cleanups.callback(scenario.delete_key, current)
        for proxy in (gateway, peer):
            _served_request(proxy, model, previous)

        gateway.post("/team/update", {"team_id": team, "organization_id": new})

        after: Final = tuple(
            eventually(
                lambda proxy=proxy: _charged_organization(gateway, _served_request(proxy, model, previous)),
                lambda organization: organization == new,
                seconds=_KEY_CACHE_OUTLIVES_SECONDS,
                return_last_on_timeout=True,
            )
            for proxy in (gateway, peer)
        )
        assert after == (new, new)


def _admin_of(gateway: Gateway, scenario: Scenario, *organizations: str) -> str:
    first, *others = organizations
    user: Final = scenario.org_member(first, "org_admin")
    for organization in others:
        gateway.post(
            "/organization/member_add",
            {"organization_id": organization, "member": {"role": "org_admin", "user_id": user}},
        )
    return scenario.key(user_id=user)


def test_an_admin_of_both_organizations_moves_the_teams_keys(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        key: Final = scenario.key(team_id=team)

        moved: Final = _move(gateway, team, new, key=_admin_of(gateway, scenario, old, new))

        assert moved.status_code == 200, moved.text
        assert (_team_organization(gateway, team), _stored_organization(gateway, key)) == (new, new)


@pytest.mark.parametrize("administers", (pytest.param("old", id="source-only"), pytest.param("new", id="target-only")))
def test_an_admin_of_one_organization_cannot_move_the_teams_keys(gateway: Gateway, administers: str) -> None:
    with gateway.scenario() as scenario:
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        key: Final = scenario.key(team_id=team)

        refused: Final = _move(
            gateway, team, new, key=_admin_of(gateway, scenario, old if administers == "old" else new)
        )

        assert refused.status_code == 403, refused.text
        assert (_team_organization(gateway, team), _stored_organization(gateway, key)) == (old, old)


def test_an_org_admin_cannot_take_keys_from_an_organization_the_team_joined_meanwhile(gateway: Gateway) -> None:
    with gateway.scenario() as scenario, ThreadPoolExecutor(1) as pool:
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        not_administered: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        key: Final = scenario.key(team_id=team)
        gateway.post("/key/update", {"key": key, "organization_id": not_administered})
        admin: Final = _admin_of(gateway, scenario, old, new)

        with _team_row_held(team) as release_after_move_to:
            move: Final = pool.submit(_move, gateway, team, new, admin)
            eventually(lambda: _updates_waiting_on_a_lock(gateway), lambda waiting: waiting == 1)
            release_after_move_to(not_administered)

        refused: Final = move.result()
        assert refused.status_code == 409, refused.text
        assert (_team_organization(gateway, team), _stored_organization(gateway, key)) == (
            not_administered,
            not_administered,
        )
