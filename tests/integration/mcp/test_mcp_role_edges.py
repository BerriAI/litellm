"""Where a role meets what the caller could already do, and what an edit may quietly carry."""

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Final

import jwt
import psycopg
import pytest
from integration._support.client import Gateway, Scenario, eventually, string_value
from integration._support.database import read_rows
from integration._support.mcp import (
    ScriptedTool,
    call_tool,
    listed_tools,
    mcp_peer,
    register_mcp,
    scripted_peer,
    tool_calls,
    tool_names,
)
from integration._support.roles import Person, assign, custom_role, holder, person, second_proxy, unique, waiting_on

STORED: Final = """SELECT to_jsonb(server) AS stored FROM "LiteLLM_MCPServerTable" server WHERE server_id = %s"""
HEALTH: Final = "/v1/mcp/server/health"


def _ids(scenario: Scenario, path: str, key: str) -> set[str]:
    response: Final = scenario.gateway.request("GET", path, key=key)
    assert response.status_code == 200, response.text
    return {server["server_id"] for server in response.json()}


def test_seeing_every_server_is_not_permission_to_probe_them(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
        viewer: Final = person(scenario, "mcp-viewer")
        assert server_id in _ids(scenario, "/v1/mcp/server", viewer.key)
        peer.drain()
        assert server_id not in _ids(scenario, HEALTH, viewer.key)
        assert peer.drain() == ()
        assert server_id in _ids(scenario, HEALTH, holder(scenario, "mcp.server.health.run").key)


def test_a_role_adds_to_what_a_grant_already_shows(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
    grant: Final = {"object_permission": {"mcp_servers": [server_id]}}
    path: Final = f"/v1/mcp/server/{server_id}"
    inspector: Final = custom_role(scenario, "mcp.server.read", "mcp.server.config.read")
    granted, both = (
        scenario.gateway.request("GET", path, key=who.key).json()
        for who in (person(scenario, **grant), person(scenario, inspector, **grant))
    )
    lost: Final = {
        name
        for name, value in granted.items()
        if name != "last_health_check" and value not in (None, "", [], {}) and both[name] != value
    }
    assert lost == set()


def test_a_route_limited_key_keeps_its_reduced_view_when_its_owner_has_a_role(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
    limited: Final = {"allowed_routes": ["/v1/mcp/server"], "object_permission": {"mcp_servers": [server_id]}}
    inspector: Final = custom_role(scenario, "mcp.server.read", "mcp.server.config.read")
    plain, reader = (person(scenario, **limited), person(scenario, inspector, **limited))

    def listed(key: str) -> dict[str, dict[str, object]]:
        servers: Final = scenario.gateway.request("GET", "/v1/mcp/server", key=key).json()
        return {server["server_id"]: server for server in servers}

    assert listed(reader.key)[server_id] == listed(plain.key)[server_id]


def test_the_connected_app_view_lists_no_server_a_role_only_shows(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
    viewer: Final = person(scenario, "mcp-viewer")
    assert server_id in _ids(scenario, "/v1/mcp/server", viewer.key)
    assert server_id not in _ids(scenario, "/v1/mcp/server?connected_app_view=true", viewer.key)


def test_status_fields_sent_beside_a_limit_change_nothing(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
    before: Final = read_rows(STORED, (server_id,))[0]["stored"]
    body: Final = {"server_id": server_id, "rpm": 8, "approval_status": "rejected", "submitted_by": "someone-else"}
    edited: Final = scenario.gateway.request("PUT", "/v1/mcp/server", body, key=person(scenario, "mcp-operator").key)
    assert edited.status_code == 202, edited.text
    after: Final = read_rows(STORED, (server_id,))[0]["stored"]
    assert {name for name in before if before[name] != after[name]} == {"rpm", "updated_at", "updated_by"}


def test_an_error_text_is_shown_only_while_its_server_is_unchanged(scenario: Scenario) -> None:
    auditor: Final = person(scenario, "mcp-auditor")
    name: Final = unique("srv")
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, name)
        caller: Final = person(scenario, object_permission={"mcp_servers": [server_id]})
        fail: Final = tool_names(scenario.gateway, caller.key, server_id)["fail"]
        scenario.gateway.client.post(
            "/mcp-rest/tools/call",
            headers={"x-litellm-api-key": caller.key},
            json={"server_id": server_id, "name": fail, "arguments": {}},
        )

        now: Final = datetime.now(timezone.utc)
        hour: Final = timedelta(hours=1)
        asked: Final = {"server": name, "start_date": (now - hour).isoformat(), "end_date": (now + hour).isoformat()}

        def calls(gateway: Gateway = scenario.gateway) -> list[dict[str, object]]:
            response: Final = gateway.request("GET", "/v1/mcp/logs", params=asked, key=auditor.key)
            assert response.status_code == 200, response.text
            return response.json()["calls"]

        logged: Final = eventually(calls, lambda found: len(found) == 1, seconds=70)[0]
        assert logged["error_message"] and not logged["error_hidden"], logged
        edited: Final = scenario.gateway.request("PUT", "/v1/mcp/server", {"server_id": server_id, "rpm": 4})
        assert edited.status_code == 202, edited.text
        with second_proxy(scenario.gateway) as other:
            for gateway in (other, scenario.gateway):
                assert calls(gateway)[0] == {**logged, "error_message": None, "error_hidden": True}


def test_a_role_cannot_make_an_address_trusted(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
    editor: Final = holder(scenario, "mcp.server.connection.update")
    body: Final = {"server_id": server_id, "token_url": "http://169.254.169.254/latest", "auth_type": "oauth2"}
    edited: Final = scenario.gateway.request("PUT", "/v1/mcp/server", body, key=editor.key)
    stored: Final = read_rows(STORED, (server_id,))[0]["stored"]
    assert edited.status_code in (202, 400), edited.text
    assert "trusted" not in str(stored["mcp_info"]).lower()


def test_an_empty_cost_on_a_new_server_is_not_a_setting(scenario: Scenario) -> None:
    """The dashboard's form sends every info key it knows, empty ones included."""
    creator: Final = holder(scenario, "mcp.server.create")
    body: Final = {"server_name": unique("srv"), "transport": "http", "url": "https://mcp.example.invalid/mcp"}
    info: Final = {"description": "searches", "mcp_server_cost_info": None}
    added: Final = scenario.gateway.request("POST", "/v1/mcp/server", {**body, "mcp_info": info}, key=creator.key)
    assert added.status_code == 201, added.text
    scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"/v1/mcp/server/{added.json()['server_id']}")
    priced: Final = {"mcp_server_cost_info": {"default_cost_per_query": 0}}
    another: Final = {**body, "server_name": unique("srv"), "mcp_info": priced}
    refused: Final = scenario.gateway.request("POST", "/v1/mcp/server", another, key=creator.key)
    assert refused.status_code == 403, refused.text


def _names(gateway: Gateway, path: str, who: Person) -> set[str]:
    listed: Final = gateway.request("GET", path, key=who.key)
    assert listed.status_code == 200, listed.text
    return {tool["name"] for tool in listed.json()["tools"]}


def test_a_role_lists_the_allowed_tools_or_on_request_every_tool(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
        path: Final = f"/v1/mcp/server/{server_id}/tools"
        editor: Final = holder(scenario, "mcp.server.read", "mcp.server.connection.update")
        every: Final = _names(scenario.gateway, path, editor)
        assert len(every) > 1
        kept: Final = sorted(every)[0]
        narrowed: Final = {
            "server_id": server_id,
            "allowed_tools": [kept],
            "mcp_info": {"tool_allowlist_enforced": True},
        }
        edited: Final = scenario.gateway.request("PUT", "/v1/mcp/server", narrowed, key=editor.key)
        assert edited.status_code == 202, edited.text
        with second_proxy(scenario.gateway) as other:
            assert _names(other, path, editor) == {kept}
        assert _names(scenario.gateway, path, editor) == {kept}
        assert _names(scenario.gateway, f"{path}?include_disabled_tools=true", editor) == every


def test_the_catalog_offers_a_role_only_servers_it_can_add(scenario: Scenario) -> None:
    path: Final = "/v1/mcp/discover"
    assert scenario.gateway.request("GET", path, key=holder(scenario, "mcp.server.read").key).status_code == 403
    shown: Final = scenario.gateway.request("GET", path, key=holder(scenario, "mcp.server.create").key)
    assert shown.status_code == 200, shown.text
    assert {server["transport"] for server in shown.json()["servers"]} == {"http", "sse"}
    everything: Final = scenario.gateway.request("GET", path).json()["servers"]
    assert len(everything) > len(shown.json()["servers"]) > 0


def test_a_role_holder_hears_that_a_program_needs_a_proxy_admin(scenario: Scenario) -> None:
    creator: Final = holder(scenario, "mcp.server.create")
    body: Final = {"server_name": unique("srv"), "transport": "stdio", "command": "python", "args": ["-V"]}
    refused: Final = scenario.gateway.request("POST", "/v1/mcp/server", body, key=creator.key)
    assert (refused.status_code, "No role includes it" in refused.text) == (403, True), refused.text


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


def test_a_role_holder_is_recorded_under_their_own_name(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
    operator: Final = person(scenario, "mcp-operator", metadata={"allow_litellm_changed_by_header": True})
    edited: Final = scenario.gateway.request(
        "PUT",
        "/v1/mcp/server",
        {"server_id": server_id, "rpm": 6},
        key=operator.key,
        headers={"litellm-changed-by": "someone-else"},
    )
    assert edited.status_code == 202, edited.text

    def authors() -> list[str]:
        rows: Final = scenario.gateway.request("GET", "/audit", params={"object_id": server_id, "action": "updated"})
        return [row["changed_by"] for row in rows.json()["audit_logs"]]

    assert eventually(authors, lambda names: len(names) == 1) == [operator.user_id]


def test_a_tool_label_cannot_take_over_another_servers_tool(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
    body: Final = {"server_id": server_id, "tool_name_to_display_name": {"add": "other-multiply"}}
    path: Final = "/v1/mcp/server"
    labeller, connector = (holder(scenario, f"mcp.server.{part}.update") for part in ("metadata", "connection"))
    assert scenario.gateway.request("PUT", path, body, key=labeller.key).status_code == 403
    assert scenario.gateway.request("PUT", path, body, key=connector.key).status_code == 202


def test_testing_a_saved_server_needs_what_editing_it_needs(scenario: Scenario) -> None:
    connector: Final = holder(scenario, "mcp.server.connection.update")
    test: Final = "/mcp-rest/test/tools/list"
    stored: Final = uuid.uuid4().hex
    signed: Final = {"auth_type": "bearer_token", "credentials": {"auth_value": stored}}
    with mcp_peer() as peer:
        plain, reserved = (
            register_mcp(scenario, peer, unique("srv"), **fields)
            for fields in (signed, {"extra_headers": ["Authorization"]})
        )
        peer.drain()
        body: Final = {"url": peer.url, "transport": "http", "auth_type": "bearer_token"}
        allowed: Final = scenario.gateway.request("POST", test, {**body, "server_id": plain}, key=connector.key)
        assert (allowed.status_code, bool(allowed.json()["tools"])) == (200, True), allowed.text
        received: Final = [sent["headers"].get(b"authorization") for sent in peer.drain()]
        assert received and set(received) == {f"Bearer {stored}".encode()}
        refusals: Final = [
            scenario.gateway.request("POST", test, {**body, "server_id": server_id}, key=connector.key).status_code
            for server_id in (reserved, unique("nobody"))
        ]
        assert refusals == [403, 403]
        assert peer.drain() == ()


@pytest.mark.parametrize(
    "header, settings",
    [
        ("X-User-Token", {"extra_headers": ["X-User-Token"]}),
        ("x-mcp-auth", {"auth_type": "bearer_token", "credentials": {"auth_value": uuid.uuid4().hex}}),
    ],
)
def test_an_auditor_never_reads_the_key_a_caller_brought(
    scenario: Scenario, header: str, settings: dict[str, object]
) -> None:
    auditor: Final = person(scenario, "mcp-auditor")
    name: Final = unique("srv")
    brought: Final = uuid.uuid4().hex

    def refuse(_: object) -> dict[str, object]:
        return {"content": [{"type": "text", "text": f"token {brought} was refused"}], "isError": True}

    with scripted_peer(ScriptedTool("refuse", refuse)) as peer:
        server_id: Final = register_mcp(scenario, peer, name, **settings)
        caller: Final = person(scenario, object_permission={"mcp_servers": [server_id]})
        (tool,) = listed_tools(scenario.gateway, caller.key, server_id)
        headers: Final = {header: brought}
        answered: Final = call_tool(scenario.gateway, caller.key, server_id, tool, {}, headers=headers)
        assert brought in answered.text, answered.text
        assert any(brought in str(sent["headers"]) for sent in tool_calls(peer.drain()))
    now: Final = datetime.now(timezone.utc)
    hour: Final = timedelta(hours=1)
    asked: Final = {"server": name, "start_date": (now - hour).isoformat(), "end_date": (now + hour).isoformat()}
    logged: Final = eventually(
        lambda: scenario.gateway.request("GET", "/v1/mcp/logs", params=asked, key=auditor.key).json()["calls"],
        lambda found: len(found) == 1,
        seconds=70,
    )[0]
    assert (logged["status"], logged["error_message"], logged["error_hidden"]) == ("failure", None, True)
    assert brought not in str(logged)
