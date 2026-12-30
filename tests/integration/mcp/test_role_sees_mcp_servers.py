"""What `mcp.server.read` and `mcp.server.health.run` open on the MCP management routes, and nothing else."""

import uuid
from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration._support.database import write_rows
from integration._support.mcp import McpCaller, mcp_peer, register_mcp
from integration._support.mcp_roles import template_role
from integration._support.process import OwnedState, owned_proxy
from integration._support.sign_in import signed_in
from integration._support.wire import Reply, wire_server
from integration._support.roles import roles_on
from mcp.server.mcpserver import MCPServer

ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
UNASSIGN: Final = 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s'
CREATE_ROLE: Final = (
    'INSERT INTO "LiteLLM_Role" (role_id, name, permissions, created_by, updated_by) VALUES (%s, %s, %s, %s, %s)'
)
DELETE_ROLE: Final = 'DELETE FROM "LiteLLM_Role" WHERE role_id = %s'

NOTHING: Final = (False, False, 403, 403)
READS: Final = (True, False, 200, 200)
CHECKS: Final = (False, True, 403, 403)
INSPECTS: Final = (True, True, 200, 200)
# Written by hand from the design: (in the list, in the health list, opens the server, lists its tools).
OPENS: Final = {
    "mcp.server.read": READS,
    "mcp.server.health.run": CHECKS,
    "mcp.server.config.read": NOTHING,
    "mcp.toolset.read": NOTHING,
    "mcp.server.limits.update": NOTHING,
    "mcp.server.metadata.update": NOTHING,
    "mcp.server.connection.update": NOTHING,
    "mcp.server.create": NOTHING,
    "mcp.server.delete": NOTHING,
    "mcp.toolset.create": NOTHING,
    "mcp.toolset.update": NOTHING,
    "mcp.toolset.delete": NOTHING,
    "mcp.submission.read": NOTHING,
    "mcp.submission.approve": NOTHING,
    "mcp.logs.read": NOTHING,
    "mcp.audit.read": NOTHING,
    "guardrail.read": NOTHING,
    "guardrail.test": NOTHING,
    "guardrail.create": NOTHING,
    "guardrail.update": NOTHING,
    "guardrail.delete": NOTHING,
    "guardrail.submission.read": NOTHING,
    "guardrail.submission.approve": NOTHING,
}
TEMPLATES: Final = {
    "MCP Viewer": READS,
    "MCP Operator": INSPECTS,
    "MCP Auditor": INSPECTS,
    "MCP Security Reviewer": INSPECTS,
    "MCP Admin": INSPECTS,
}


@pytest.fixture(scope="module")
def two_proxies(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, ...]]:
    with (
        owned_proxy(
            session_gateway,
            tmp_path_factory.mktemp("first"),
            {},
            config=roles_on(tmp_path_factory.mktemp("config")),
            state=OwnedState.SHARED_WITH_WORKER,
        ) as first,
        owned_proxy(
            session_gateway,
            tmp_path_factory.mktemp("second"),
            {},
            config=roles_on(tmp_path_factory.mktemp("config")),
            state=OwnedState.SHARED_WITH_WORKER,
        ) as second,
    ):
        yield first, second


def _give(scenario: Scenario, user_id: str, *permissions: str) -> None:
    role_id: Final = f"custom-{uuid.uuid4().hex}"
    write_rows(CREATE_ROLE, (role_id, role_id, list(permissions), "admin", "admin"))
    scenario.cleanups.callback(write_rows, DELETE_ROLE, (role_id,))
    write_rows(ASSIGN, (user_id, role_id, "admin"))


def _answers(proxy: Gateway, key: str, server_id: str) -> tuple[tuple[int, object], ...]:
    """The four read routes. Health is cut down to this server, so that other tests' servers do not count."""
    listed: Final = proxy.request("GET", "/v1/mcp/server", key=key)
    health: Final = proxy.request("GET", "/v1/mcp/server/health", key=key, params={"server_ids": server_id})
    one: Final = proxy.request("GET", f"/v1/mcp/server/{server_id}", key=key)
    tools: Final = proxy.request("GET", f"/v1/mcp/server/{server_id}/tools", key=key)
    return (
        (listed.status_code, [each for each in listed.json() if each["server_id"] == server_id]),
        (health.status_code, health.json()),
        (one.status_code, _without_clock(one.json())),
        (tools.status_code, tools.json()),
    )


def _without_clock(body: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in body.items() if key != "last_health_check"}


def _opened(answers: tuple[tuple[int, object], ...]) -> tuple[bool, bool, int, int]:
    listed, health, one, tools = answers
    assert (listed[0], health[0]) == (200, 200)
    return bool(listed[1]), bool(health[1]), one[0], tools[0]


def test_each_permission_opens_exactly_what_the_design_says(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    secret: Final = f"zqmarker{uuid.uuid4().hex}"
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(first, scenario, user_id)
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    with mcp_peer() as peer, first.scenario() as servers:
        server_id: Final = register_mcp(
            servers,
            peer,
            "roleread" + uuid.uuid4().hex[:8],
            url=f"{peer.url}?key={secret}",
            auth_type="bearer_token",
            credentials={"auth_value": secret},
            static_headers={"X-Integration-Secret": secret},
            env_vars=[{"name": "UPSTREAM_TOKEN", "value": secret, "scope": "global"}],
        )
        nothing: Final = _answers(second, key, server_id)
        assert _opened(nothing) == NOTHING

        for permission, expected in OPENS.items():
            _give(scenario, user_id, permission)
            answers = _answers(second, key, server_id)  # rebind-ok: one permission per turn
            assert (permission, _opened(answers)) == (permission, expected)
            assert secret not in str(answers), permission
            write_rows(UNASSIGN, (user_id,))
            assert _answers(first, key, server_id) == nothing, permission

        for template, expected in TEMPLATES.items():
            write_rows(ASSIGN, (user_id, template_role(scenario, template), "admin"))
            answers = _answers(second, key, server_id)  # rebind-ok: one role per turn
            assert (template, _opened(answers)) == (template, expected)
            assert secret not in str(answers), template
            write_rows(UNASSIGN, (user_id,))

        _give(scenario, user_id, *OPENS)
        everything: Final = _answers(second, key, server_id)
        assert _opened(everything) == INSPECTS
        assert secret not in str(everything)


def test_the_same_persons_ordinary_key_gets_nothing_from_a_role(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    ordinary: Final = scenario.key(user_id=user_id)
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    with mcp_peer() as peer, first.scenario() as servers:
        server_id: Final = register_mcp(servers, peer, "roleown" + uuid.uuid4().hex[:8])
        before: Final = _answers(second, ordinary, server_id)

        write_rows(ASSIGN, (user_id, template_role(scenario, "MCP Admin"), "admin"))
        assert _answers(second, ordinary, server_id) == before
        assert _opened(before) == NOTHING
        assert _opened(_answers(second, signed_in(first, scenario, user_id), server_id)) == INSPECTS


def test_a_server_opened_by_a_viewer_calls_the_upstream_only_for_its_tools(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(first, scenario, user_id)
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    write_rows(ASSIGN, (user_id, template_role(scenario, "MCP Viewer"), "admin"))
    with mcp_peer() as peer, first.scenario() as servers:
        server_id: Final = register_mcp(servers, peer, "roleview" + uuid.uuid4().hex[:8])
        second.request("GET", "/v1/mcp/server", key=key)
        peer.drain()

        one: Final = second.request("GET", f"/v1/mcp/server/{server_id}", key=key)
        assert (one.status_code, one.json()["status"], one.json()["url"]) == (200, "unknown", None)
        assert peer.drain() == ()

        tools: Final = second.request("GET", f"/v1/mcp/server/{server_id}/tools", key=key)
        assert tools.status_code == 200, tools.text
        assert sorted(tool["name"] for tool in tools.json()["tools"]) == ["add", "fail", "multiply"]
        assert {call["body"]["method"] for call in peer.drain()} >= {"tools/list"}


def test_a_role_adds_to_what_a_callers_own_grant_shows_and_takes_nothing_away(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    with mcp_peer() as peer, first.scenario() as servers:
        server_id: Final = register_mcp(servers, peer, "rolemine" + uuid.uuid4().hex[:8], description="mine")
        user_id: Final = scenario.user(user_role="internal_user", object_permission={"mcp_servers": [server_id]})
        scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
        key: Final = signed_in(first, scenario, user_id)
        limited: Final = scenario.key(
            user_id=user_id, object_permission={"mcp_servers": [server_id]}, allowed_routes=["mcp_routes"]
        )
        team_key: Final = scenario.key(user_id=user_id, team_id=scenario.team())
        own: Final = scenario.key(user_id=user_id, object_permission={"mcp_servers": [server_id]})
        before: Final = _answers(second, key, server_id)
        admin: Final = template_role(scenario, "MCP Admin")
        others_before: Final = tuple(_answers(second, each, server_id) for each in (limited, team_key, own))

        write_rows(ASSIGN, (user_id, admin, "admin"))
        after: Final = _answers(second, key, server_id)
        for seen, shown in ((before[0][1][0], after[0][1][0]), (before[2][1], after[2][1])):
            assert {name: shown[name] for name, value in seen.items() if value not in (None, "", [], {})} == {
                name: {**shown[name], **value} if isinstance(value, dict) else value
                for name, value in seen.items()
                if value not in (None, "", [], {})
            }
        assert not after[2][1]["static_headers"]
        assert tuple(_answers(second, each, server_id) for each in (limited, team_key, own)) == others_before

        for query in ({"user_id": user_id}, {"connected_app_view": "true"}):
            with_role: Final = first.request("GET", "/v1/mcp/server", key=key, params=query).json()  # rebind-ok: loop
            write_rows(UNASSIGN, (user_id,))
            assert first.request("GET", "/v1/mcp/server", key=key, params=query).json() == with_role
            write_rows(ASSIGN, (user_id, admin, "admin"))


def test_a_pending_server_stays_closed_to_a_role(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(first, scenario, user_id)
    submitter: Final = scenario.key(team_id=scenario.team())
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    name: Final = "rolepend" + uuid.uuid4().hex[:8]
    registered: Final = first.request(
        "POST",
        "/v1/mcp/server/register",
        {"server_name": name, "alias": name, "url": "https://mcp.example.com/mcp", "transport": "http"},
        key=submitter,
    )
    assert registered.status_code == 201, registered.text
    server_id: Final = registered.json()["server_id"]
    scenario.cleanups.callback(first.request, "DELETE", f"/v1/mcp/server/{server_id}")
    before: Final = second.request("GET", f"/v1/mcp/server/{server_id}", key=key)

    write_rows(ASSIGN, (user_id, template_role(scenario, "MCP Admin"), "admin"))
    after: Final = second.request("GET", f"/v1/mcp/server/{server_id}", key=key)
    assert (before.status_code, after.status_code, after.json()) == (403, 403, before.json())
    assert second.request("GET", f"/v1/mcp/server/{server_id}/tools", key=key).status_code == 404


def test_a_failing_upstream_is_described_in_our_words(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    first, second = two_proxies
    said: Final = f"zqmarker{uuid.uuid4().hex}"
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(first, scenario, user_id)
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    write_rows(ASSIGN, (user_id, template_role(scenario, "MCP Operator"), "admin"))
    name: Final = "rolefail" + uuid.uuid4().hex[:8]
    with wire_server(lambda _: Reply(status=500, body=f'{{"error": "{said}"}}'.encode())) as upstream:
        created: Final = first.request(
            "POST",
            "/v1/mcp/server",
            {"server_name": name, "alias": name, "url": f"{upstream.url}/mcp?key={said}", "transport": "http"},
        )
        assert created.status_code == 201, created.text
        server_id: Final = created.json()["server_id"]
        scenario.cleanups.callback(first.request, "DELETE", f"/v1/mcp/server/{server_id}")

        one: Final = second.request("GET", f"/v1/mcp/server/{server_id}", key=key)
        tools: Final = second.request("GET", f"/v1/mcp/server/{server_id}/tools", key=key)
        assert one.status_code == 200, one.text
        assert one.json()["health_check_error"] == "The server answered with HTTP status 500."
        assert tools.status_code == 502, tools.text
        assert tools.json()["detail"]["error"].startswith("The MCP server did not list its tools.")
        assert said not in one.text + tools.text


def test_a_role_changes_nothing_while_roles_are_off(scenario: Scenario, gateway: Gateway) -> None:
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(gateway, scenario, user_id)
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    with mcp_peer() as peer, gateway.scenario() as servers:
        server_id: Final = register_mcp(servers, peer, "roleoff" + uuid.uuid4().hex[:8])
        before: Final = _answers(gateway, key, server_id)
        write_rows(ASSIGN, (user_id, template_role(scenario, "MCP Admin"), "admin"))
        assert _answers(gateway, key, server_id) == before
        assert before[3] == (404, {"detail": "Not Found"})


def _searches(answer: str, tool: str) -> MCPServer:
    service: Final = MCPServer(answer)
    service.add_tool(lambda: answer, name=tool)
    return service


def test_listing_a_server_for_management_does_not_move_a_call_by_bare_name(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    tool: Final = f"search_{uuid.uuid4().hex[:8]}"
    user_id: Final = scenario.user(user_role="internal_user")
    reader: Final = signed_in(first, scenario, user_id)
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    write_rows(ASSIGN, (user_id, template_role(scenario, "MCP Viewer"), "admin"))
    with (
        mcp_peer(hosting=_searches("from-first", tool)) as first_peer,
        mcp_peer(hosting=_searches("from-second", tool)) as second_peer,
        first.scenario() as servers,
    ):
        granted: Final = register_mcp(servers, first_peer, "rolecalled" + uuid.uuid4().hex[:8])
        looked_at: Final = register_mcp(servers, second_peer, "rolelooked" + uuid.uuid4().hex[:8])
        caller: Final = McpCaller(second, scenario.key(object_permission={"mcp_servers": [granted]}), "mcp")
        assert caller.list_tools().ok
        assert caller.call(tool, {}).text == "from-first"

        listed: Final = second.request("GET", f"/v1/mcp/server/{looked_at}/tools", key=reader)
        assert [each["name"] for each in listed.json()["tools"]] == [tool], listed.text

        answer: Final = caller.call(tool, {})
        assert (answer.text, answer.error) == ("from-first", None)
