"""Who may read everyone's MCP tool calls on `/v1/mcp/logs`, and what a page of them holds."""

import json
import uuid
from collections.abc import Iterator, Mapping
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import write_rows
from integration._support.mcp import McpCaller, mcp_peer, register_mcp, tool_names
from integration._support.mcp_roles import template_role
from integration._support.process import OwnedState, owned_proxy
from integration._support.sign_in import signed_in

ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
UNASSIGN: Final = 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s'
ROLES_ON: Final = {"LITELLM_ENABLE_ROLES": "true"}
LOGS: Final = "/v1/mcp/logs"
MOMENT: Final = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)
GENERIC: Final = "Something went wrong with this server. A proxy admin can see the details."


@pytest.fixture(scope="module")
def roles_proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with owned_proxy(
        session_gateway, tmp_path_factory.mktemp("roles"), ROLES_ON, state=OwnedState.SHARED_WITH_WORKER
    ) as proxy:
        yield proxy


def _person(gateway: Gateway, scenario: Scenario, template: str | None = None, user_role: str = "internal_user") -> str:
    user_id: Final = scenario.user(user_role=user_role)
    key: Final = signed_in(gateway, scenario, user_id)
    if template is not None:
        write_rows(ASSIGN, (user_id, template_role(scenario, template), "admin"))
        scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    return key


def _window(days: float = 1, end: datetime | None = None) -> dict[str, str]:
    finish: Final = end or datetime.now(timezone.utc) + timedelta(hours=1)
    return {"start_date": (finish - timedelta(days=days)).isoformat(), "end_date": finish.isoformat()}


def _page(gateway: Gateway, key: str, asked: Mapping[str, str]) -> dict[str, object]:
    response: Final = gateway.request("GET", LOGS, params=asked, key=key)
    assert response.status_code == 200, response.text
    return response.json()


def _store(scenario: Scenario, server: str, seconds: int, status: str = "success", tool: str = "add") -> str:
    request_id: Final = uuid.uuid4().hex
    at: Final = (MOMENT + timedelta(seconds=seconds)).replace(tzinfo=None).isoformat()
    metadata: Final = json.dumps({"mcp_tool_call_metadata": {"name": tool, "mcp_server_name": server}})
    write_rows(
        """INSERT INTO "LiteLLM_SpendLogs" (request_id, call_type, "startTime", "endTime", status, metadata)
        VALUES (%s, 'call_mcp_tool', %s::timestamp, %s::timestamp, %s, %s::jsonb)""",
        (request_id, at, at, status, metadata),
    )
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (request_id,))
    return request_id


def test_an_auditor_sees_someone_elses_calls_and_never_their_arguments(
    scenario: Scenario, roles_proxy: Gateway
) -> None:
    auditor: Final = _person(roles_proxy, scenario, "MCP Auditor")
    name: Final = "logged" + uuid.uuid4().hex[:8]
    with mcp_peer() as peer, roles_proxy.scenario() as servers:
        server_id: Final = register_mcp(servers, peer, name)
        caller_id: Final = scenario.user(user_role="internal_user")
        key: Final = scenario.key(user_id=caller_id, object_permission={"mcp_servers": [server_id]})
        tools: Final = tool_names(roles_proxy, key, server_id)
        canary: Final = 10_000_000 + uuid.uuid4().int % 80_000_000
        client: Final = McpCaller(roles_proxy, key, "mcp")
        assert client.call(tools["add"], {"a": canary, "b": 1}).ok
        assert not client.call(tools["fail"], {}).ok

        for wanted in (name, server_id):
            page = eventually(  # rebind-ok: one spelling of the server per turn
                partial(_page, roles_proxy, auditor, {"server": wanted, **_window()}),
                lambda found: len(found["calls"]) == 2,
                seconds=70,
            )
            calls = {call["tool"].rsplit("-", 1)[-1]: call for call in page["calls"]}  # rebind-ok: one per turn
            assert {call["user_id"] for call in calls.values()} == {caller_id}
            assert {call["server_id"] for call in calls.values()} == {server_id}
            assert str(canary) not in json.dumps(page) and str(canary + 1) not in json.dumps(page)
            assert (calls["add"]["status"], calls["add"]["error_message"]) == ("success", None)
            assert calls["fail"]["status"] == "failure"
            assert calls["fail"]["error_message"] == GENERIC

        refused: Final = _store(scenario, name, 0, status="failure")
        earlier: Final = {"server": server_id, **_window(end=MOMENT + timedelta(hours=1))}
        assert [call["request_id"] for call in _page(roles_proxy, auditor, earlier)["calls"]] == [refused]


def test_only_admins_and_the_logs_permission_open_the_route(scenario: Scenario, roles_proxy: Gateway) -> None:
    def status(key: str) -> int:
        return roles_proxy.request("GET", LOGS, params=_window(), key=key).status_code

    assert status(roles_proxy.key) == 200
    assert status(_person(roles_proxy, scenario, user_role="proxy_admin_viewer")) == 200
    assert status(_person(roles_proxy, scenario, "MCP Auditor")) == 200
    assert status(_person(roles_proxy, scenario, "MCP Viewer")) == 403
    assert status(_person(roles_proxy, scenario)) == 403
    assert status(scenario.key(allowed_routes=["mcp_routes"], user_id=scenario.user(user_role="proxy_admin"))) == 403


def test_the_route_does_not_exist_while_roles_are_off(scenario: Scenario, gateway: Gateway) -> None:
    auditor: Final = _person(gateway, scenario, "MCP Auditor")
    for key in (auditor, gateway.key):
        answer: Final = gateway.request("GET", LOGS, params=_window(), key=key)  # rebind-ok: one caller per turn
        assert (answer.status_code, answer.json()) == (404, {"detail": "Not Found"})
    assert LOGS not in str(gateway.get("/routes")["routes"])
    assert LOGS not in gateway.request("GET", "/openapi.json").text


def test_pages_neither_skip_nor_repeat_calls_made_at_the_same_moment(scenario: Scenario, roles_proxy: Gateway) -> None:
    server: Final = "paged" + uuid.uuid4().hex[:8]
    stored: Final = {_store(scenario, server, seconds // 100) for seconds in range(250)}
    asked: Final = {"server": server, "page_size": "7", **_window(end=MOMENT + timedelta(hours=1))}

    def pages(cursor: str | None = None) -> Iterator[str]:
        page: Final = _page(roles_proxy, roles_proxy.key, {**asked, **({"cursor": cursor} if cursor else {})})
        yield from (call["request_id"] for call in page["calls"])
        if page["next_cursor"] is not None:
            yield from pages(page["next_cursor"])

    seen: Final = tuple(pages())
    assert (len(seen), set(seen)) == (250, stored)


def test_each_filter_narrows_the_page(scenario: Scenario, roles_proxy: Gateway) -> None:
    server: Final = "narrowed" + uuid.uuid4().hex[:8]
    failed: Final = _store(scenario, server, 0, status="failure")
    discovery: Final = _store(scenario, server, 2, tool="list")
    write_rows("""UPDATE "LiteLLM_SpendLogs" SET call_type = 'list_mcp_tools' WHERE request_id = %s""", (discovery,))
    other: Final = _store(scenario, server, 1, tool="multiply")
    write_rows('UPDATE "LiteLLM_SpendLogs" SET "user" = %s, team_id = %s WHERE request_id = %s', ("bo", "red", other))
    window: Final = _window(end=MOMENT + timedelta(hours=1))

    def found(**filters: str) -> list[str]:
        page: Final = _page(roles_proxy, roles_proxy.key, {"server": server, **window, **filters})
        return [call["request_id"] for call in page["calls"]]

    assert found() == [other, failed]
    assert found(status="failure") == [failed]
    assert found(status="success") == [other]
    assert found(tool="multiply") == [other]
    assert found(user_id="bo") == [other]
    assert found(team_id="red") == [other]
    assert found(start_date=(MOMENT + timedelta(seconds=1)).isoformat()) == [other]
    later_cursor: Final = f"{(MOMENT + timedelta(days=40)).isoformat()}|z"
    assert found(end_date=(MOMENT + timedelta(seconds=0.5)).isoformat(), cursor=later_cursor) == [failed]


@pytest.mark.parametrize("asked", [_window(days=32), {**_window(), "cursor": "nonsense"}, _window(days=-1)])
def test_a_window_or_cursor_that_makes_no_sense_is_refused(roles_proxy: Gateway, asked: dict[str, str]) -> None:
    assert roles_proxy.request("GET", LOGS, params=asked).status_code == 400


def test_an_address_saved_as_a_name_and_a_null_byte_get_no_further(scenario: Scenario, roles_proxy: Gateway) -> None:
    marker: Final = "zq" + uuid.uuid4().hex
    stored: Final = _store(scenario, f"127.0.0.1:29611/mcp/{marker}", 0, tool="bare")
    asked: Final = {"tool": "bare", **_window(end=MOMENT + timedelta(hours=1))}
    page: Final = _page(roles_proxy, roles_proxy.key, asked)
    assert [(call["request_id"], call["server_name"]) for call in page["calls"]] == [(stored, None)]
    assert marker not in json.dumps(page)
    for name in ("user_id", "team_id", "server", "tool"):
        refused = roles_proxy.request("GET", LOGS, params={**asked, name: "a\x00b"})  # rebind-ok: one per field
        assert (name, refused.status_code) == (name, 422)

    far: Final = {"start_date": "2026-03-01T00:00:00+23:00", "end_date": "2026-03-01T23:00:00+23:00"}
    assert roles_proxy.request("GET", LOGS, params=far).status_code == 200
    edge: Final = {"start_date": "0001-01-01T00:00:00+23:00", "end_date": "0001-01-01T00:00:00+23:00"}
    assert roles_proxy.request("GET", LOGS, params=edge).status_code == 400


def test_any_spelling_of_a_server_finds_the_calls_stored_under_each(scenario: Scenario, roles_proxy: Gateway) -> None:
    long: Final = "long" + uuid.uuid4().hex[:8]
    short: Final = "short" + uuid.uuid4().hex[:8]
    with mcp_peer() as peer, roles_proxy.scenario() as servers:
        server_id: Final = register_mcp(servers, peer, short, server_name=long)
        executed: Final = _store(scenario, long, 1)
        write_rows(
            """UPDATE "LiteLLM_SpendLogs" SET metadata = jsonb_set(metadata,
            '{mcp_tool_call_metadata,mcp_server_id}', to_jsonb(%s::text)) WHERE request_id = %s""",
            (server_id, executed),
        )
        refused: Final = _store(scenario, short, 0, status="failure")
        window: Final = _window(end=MOMENT + timedelta(hours=1))
        for spelling in (server_id, long, short):
            page = _page(roles_proxy, roles_proxy.key, {"server": spelling, **window})  # rebind-ok: one per turn
            assert [call["request_id"] for call in page["calls"]] == [executed, refused], spelling
