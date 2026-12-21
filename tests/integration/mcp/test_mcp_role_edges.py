"""Where a role meets what the caller could already do, and what an edit may quietly carry."""

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import jwt
import psycopg
from integration._support.client import Scenario, eventually, string_value
from integration._support.database import read_rows
from integration._support.roles import assign, waiting_on


def test_nobody_becomes_a_role_holder_through_the_team_they_share(scenario: Scenario) -> None:
    team_id: Final = scenario.team()
    team_admin, target, colleague = (scenario.member(team_id, role=role) for role in ("admin", "user", "user"))
    assign(scenario.gateway, target, "mcp-viewer")
    key: Final = scenario.key(user_id=team_admin)

    def invite(user_id: str) -> int:
        return scenario.gateway.request("POST", "/invitation/new", {"user_id": user_id}, key=key).status_code

    assert (invite(colleague), invite(target)) == (200, 400)
    team_key: Final = scenario.key(user_id=target, team_id=team_id)
    held: Final = scenario.gateway.request("GET", "/management/v1/users/me/permissions", key=team_key)
    assert (held.status_code, held.json()["permissions"]) == (200, []), held.text


def test_a_role_ends_the_open_invitations_a_team_admin_made(scenario: Scenario) -> None:
    team_id: Final = scenario.team()
    team_admin, target = (scenario.member(team_id, role=role) for role in ("admin", "user"))
    keys: Final = (scenario.key(user_id=team_admin), None)

    def invite(key: str | None) -> str:
        made: Final = scenario.gateway.request("POST", "/invitation/new", {"user_id": target}, key=key)
        assert made.status_code == 200, made.text
        return made.json()["id"]

    def opens(link: str) -> bool:
        answer: Final = scenario.gateway.request("GET", "/onboarding/get_token", params={"invite_link": link})
        return answer.status_code == 200

    links: Final = tuple(invite(key) for key in keys)
    assert [opens(link) for link in links] == [True, True]
    assign(scenario.gateway, target, "mcp-viewer")
    assert [opens(link) for link in links] == [False, True]


def test_a_team_invitation_issued_during_a_grant_cannot_outlive_it(scenario: Scenario) -> None:
    team_id: Final = scenario.team()
    manager, target = (scenario.member(team_id, role=role) for role in ("admin", "user"))
    key: Final = scenario.key(user_id=manager)
    path: Final = "/invitation/new"
    old: Final = scenario.gateway.post(path, {"user_id": target}, key=key)
    with ThreadPoolExecutor(2) as together, psycopg.connect(os.environ["DATABASE_URL"]) as lock:
        lock.execute('SELECT 1 FROM "LiteLLM_InvitationLink" WHERE id = %s FOR UPDATE', (old["id"],))
        grant: Final = together.submit(assign, scenario.gateway, target, "mcp-viewer")
        eventually(lambda: waiting_on("LiteLLM_InvitationLink"), lambda count: count == 1)
        invite: Final = together.submit(scenario.gateway.request, "POST", path, {"user_id": target}, key=key)
        eventually(lambda: waiting_on("pg_advisory_xact_lock"), lambda count: count >= 1)
        lock.rollback()
        grant.result()
        assert invite.result().status_code in (400, 403)
    assert read_rows('SELECT id FROM "LiteLLM_InvitationLink" WHERE user_id = %s AND NOT is_accepted', (target,)) == []


def test_an_invitation_being_claimed_while_its_user_gains_a_role_sets_no_password(scenario: Scenario) -> None:
    team_id: Final = scenario.team()
    team_admin, target = (scenario.member(team_id, role=role) for role in ("admin", "user"))
    invitation: Final = scenario.gateway.post(
        "/invitation/new", {"user_id": target}, key=scenario.key(user_id=team_admin)
    )
    link: Final = string_value(invitation["id"])
    opened: Final = scenario.gateway.get("/onboarding/get_token", {"invite_link": link})
    session: Final = jwt.decode(string_value(opened["token"]), options={"verify_signature": False})["key"]
    claim: Final = {"invitation_link": link, "user_id": target, "password": f"Aa1!{uuid.uuid4().hex}"}

    with ThreadPoolExecutor(2) as together, psycopg.connect(os.environ["DATABASE_URL"]) as holds_the_row:
        holds_the_row.execute('SELECT 1 FROM "LiteLLM_InvitationLink" WHERE id = %s FOR UPDATE', (link,))
        granted: Final = together.submit(assign, scenario.gateway, target, "mcp-viewer")
        eventually(lambda: waiting_on("LiteLLM_InvitationLink"), lambda count: count == 1)
        claimed: Final = together.submit(
            scenario.gateway.request, "POST", "/onboarding/claim_token", claim, key=session
        )
        eventually(lambda: waiting_on("LiteLLM_InvitationLink"), lambda count: count == 2)
        holds_the_row.rollback()
        granted.result()
        assert claimed.result().status_code == 401, claimed.result().text
    stored: Final = read_rows('SELECT password FROM "LiteLLM_UserTable" WHERE user_id = %s', (target,))
    assert stored == [{"password": None}]
