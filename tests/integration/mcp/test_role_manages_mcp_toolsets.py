"""What `mcp.toolset.read` shows and `mcp.toolset.create`, `.update` and `.delete` change."""

import json
import os
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import psycopg
import pytest
from integration._support.client import Gateway, Scenario
from integration._support.database import read_rows, write_rows
from integration._support.mcp_roles import holder, saved_server, two_role_proxies

READ: Final = "mcp.toolset.read"
WRITE: Final = ("mcp.toolset.create", "mcp.toolset.update", "mcp.toolset.delete")
STORED: Final = 'SELECT toolset_name, description FROM "LiteLLM_MCPToolsetTable" WHERE toolset_id = %s'
TAKEN: Final = {"detail": {"error": "An MCP access group already uses this name."}}

ENTRIES: Final = 'SELECT tools AS tools FROM "LiteLLM_MCPToolsetTable" WHERE toolset_id = %s'
WAITING: Final = (
    "SELECT 1 AS waiting FROM pg_stat_activity WHERE wait_event_type = 'Lock' "
    "AND query LIKE '%%LiteLLM_MCPToolsetTable%%FOR UPDATE%%'"
)


@pytest.fixture(scope="module")
def two_proxies(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Gateway, Gateway]]:
    yield from two_role_proxies(session_gateway, tmp_path_factory)


def _name() -> str:
    return f"toolset_{uuid.uuid4().hex[:12]}"


def _created(proxy: Gateway, scenario: Scenario, key: str, **fields: object) -> str:
    body: Final = {"toolset_name": _name(), "tools": [], **fields}
    response: Final = proxy.request("POST", "/v1/mcp/toolset", body, key=key)
    assert response.status_code == 201, response.text
    toolset_id: Final = str(response.json()["toolset_id"])
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_MCPToolsetTable" WHERE toolset_id = %s', (toolset_id,))
    return toolset_id


def _listed(proxy: Gateway, key: str) -> set[str]:
    response: Final = proxy.request("GET", "/v1/mcp/toolset", key=key)
    assert response.status_code == 200, response.text
    return {str(each["toolset_id"]) for each in response.json()}


def test_read_shows_every_toolset_and_changes_none(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    toolset_id: Final = _created(first, scenario, first.key)
    reader, nobody = holder(scenario, READ), holder(scenario)

    one: Final = second.request("GET", f"/v1/mcp/toolset/{toolset_id}", key=reader)
    refused: Final = second.request("GET", f"/v1/mcp/toolset/{toolset_id}", key=nobody)
    writes: Final = (
        second.request("POST", "/v1/mcp/toolset", {"toolset_name": _name(), "tools": []}, key=reader),
        second.request("PUT", "/v1/mcp/toolset", {"toolset_id": toolset_id, "description": "n"}, key=reader),
        second.request("DELETE", f"/v1/mcp/toolset/{toolset_id}", key=reader),
    )

    assert toolset_id in _listed(second, reader)
    assert _listed(second, nobody) == set()
    assert (one.status_code, one.json()["toolset_id"]) == (200, toolset_id)
    assert refused.status_code == 403, refused.text
    assert [response.status_code for response in writes] == [403, 403, 403]


@pytest.mark.parametrize(
    "permission, answers", [(WRITE[0], [201, 403, 403]), (WRITE[1], [403, 200, 403]), (WRITE[2], [403, 403, 202])]
)
def test_each_permission_makes_only_its_own_change(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway], permission: str, answers: list[int]
) -> None:
    first, second = two_proxies
    toolset_id: Final = _created(first, scenario, first.key)
    key: Final = holder(scenario, permission)

    made: Final = second.request("POST", "/v1/mcp/toolset", {"toolset_name": _name(), "tools": []}, key=key)
    if made.status_code == 201:
        scenario.cleanups.callback(first.request, "DELETE", f"/v1/mcp/toolset/{made.json()['toolset_id']}")
    changed: Final = second.request("PUT", "/v1/mcp/toolset", {"toolset_id": toolset_id, "description": "n"}, key=key)
    removed: Final = second.request("DELETE", f"/v1/mcp/toolset/{toolset_id}", key=key)

    assert [made.status_code, changed.status_code, removed.status_code] == answers
    assert len(read_rows(STORED, (toolset_id,))) == (0 if permission == WRITE[2] else 1)


def test_with_roles_off_a_holder_is_told_nothing_about_toolset_servers(gateway: Gateway, scenario: Scenario) -> None:
    saved_server(gateway, scenario)

    assert _marks(gateway, holder(scenario, *WRITE)) == {}


def test_with_roles_off_a_holder_is_answered_like_anyone_else(gateway: Gateway, scenario: Scenario) -> None:
    toolset_id: Final = _created(gateway, scenario, gateway.key)
    name: Final = _name()

    def answers(key: str) -> list[tuple[int, object]]:
        requests: Final = (
            ("GET", "/v1/mcp/toolset", None),
            ("GET", f"/v1/mcp/toolset/{toolset_id}", None),
            ("POST", "/v1/mcp/toolset", {"toolset_name": name, "tools": []}),
            ("PUT", "/v1/mcp/toolset", {"toolset_id": toolset_id, "description": "changed"}),
            ("DELETE", f"/v1/mcp/toolset/{toolset_id}", None),
        )
        responses: Final = (gateway.request(method, path, body, key=key) for method, path, body in requests)
        return [(response.status_code, response.json()) for response in responses]

    by_holder: Final = answers(holder(scenario, READ, *WRITE))

    assert by_holder == answers(holder(scenario))
    assert [status for status, _ in by_holder] == [200, 403, 403, 403, 403]
    assert by_holder[0][1] == []
    (stored,) = read_rows(STORED, (toolset_id,))
    assert stored["description"] is None


def test_write_without_read_answers_an_edit_with_only_what_was_sent(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    writer: Final = holder(scenario, *WRITE)
    server_id: Final = saved_server(first, scenario)
    toolset_id: Final = _created(
        first,
        scenario,
        writer,
        description="kept by the store",
        tools=[{"server_id": server_id, "tool_name": "search"}],
    )
    name: Final = _name()

    edited: Final = second.request(
        "PUT", "/v1/mcp/toolset", {"toolset_id": toolset_id, "toolset_name": name}, key=writer
    )
    (stored,) = read_rows(STORED, (toolset_id,))

    assert edited.status_code == 200, edited.text
    assert edited.json() == {"toolset_id": toolset_id, "toolset_name": name}
    assert stored == {"toolset_name": name, "description": "kept by the store"}
    assert _listed(second, writer) == set()
    assert second.request("GET", f"/v1/mcp/toolset/{toolset_id}", key=writer).status_code == 403
    assert second.request("DELETE", f"/v1/mcp/toolset/{toolset_id}", key=writer).status_code == 202
    assert read_rows(STORED, (toolset_id,)) == []


def test_only_a_proxy_admin_gives_a_toolset_the_name_of_an_access_group(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    group: Final = f"group_{uuid.uuid4().hex[:12]}"
    saved_server(first, scenario, mcp_access_groups=[group])
    writer: Final = holder(scenario, READ, *WRITE)
    toolset_id: Final = _created(first, scenario, writer)

    created: Final = second.request("POST", "/v1/mcp/toolset", {"toolset_name": group, "tools": []}, key=writer)
    renamed: Final = second.request(
        "PUT", "/v1/mcp/toolset", {"toolset_id": toolset_id, "toolset_name": group}, key=writer
    )

    assert (created.status_code, created.json()) == (409, TAKEN)
    assert (renamed.status_code, renamed.json()) == (409, TAKEN)
    _created(second, scenario, second.key, toolset_name=group)


def _tool(server_id: str, tool_name: str = "search") -> dict[str, str]:
    return {"server_id": server_id, "tool_name": tool_name}


def _closed(server_id: str) -> dict[str, object]:
    return {"detail": {"error": f"Only a proxy admin can add a tool of MCP server '{server_id}' to a toolset."}}


def _entries(toolset_id: str) -> object:
    (row,) = read_rows(ENTRIES, (toolset_id,))
    stored: Final = row["tools"]
    return json.loads(stored) if isinstance(stored, str) else stored


def _program(proxy: Gateway, scenario: Scenario) -> str:
    server_id: Final = saved_server(proxy, scenario)
    write_rows('UPDATE "LiteLLM_MCPServerTable" SET transport = %s WHERE server_id = %s', ("stdio", server_id))
    return server_id


def test_a_role_adds_only_tools_of_servers_it_may_hand_out(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    writer: Final = holder(scenario, READ, *WRITE)
    remote, program, waiting = saved_server(first, scenario), _program(first, scenario), saved_server(first, scenario)
    write_rows(
        'UPDATE "LiteLLM_MCPServerTable" SET approval_status = %s WHERE server_id = %s', ("pending_review", waiting)
    )
    missing: Final = str(uuid.uuid4())

    closed: Final = (program, waiting, missing)
    refused: Final = tuple(
        second.request(
            "POST", "/v1/mcp/toolset", {"toolset_name": _name(), "tools": [_tool(remote), _tool(each)]}, key=writer
        )
        for each in closed
    )
    answered: Final = [(response.status_code, response.json()) for response in refused]
    assert answered == [(403, _closed(each)) for each in closed]
    made_by_admin: Final = _created(first, scenario, first.key, tools=[_tool(program), _tool(remote)])

    def edit(*tools: dict[str, str]) -> tuple[int, object]:
        response: Final = second.request(
            "PUT", "/v1/mcp/toolset", {"toolset_id": made_by_admin, "tools": list(tools)}, key=writer
        )
        return response.status_code, response.json()

    assert edit(_tool(remote), _tool(program), _tool(remote, "fetch"))[0] == 200
    assert edit(_tool(program), _tool(program, "fetch")) == (403, _closed(program))
    assert edit(_tool(program), _tool(waiting)) == (403, _closed(waiting))
    assert _entries(made_by_admin) == [_tool(remote), _tool(program), _tool(remote, "fetch")]
    assert edit(_tool(remote))[0] == 200
    assert edit(_tool(remote), _tool(program)) == (403, _closed(program))
    assert _entries(made_by_admin) == [_tool(remote)]


def _marks(proxy: Gateway, key: str) -> dict[str, object]:
    """``can_add_to_toolset`` of every listed server that carries it."""
    response: Final = proxy.request("GET", "/v1/mcp/server", key=key)
    assert response.status_code == 200, response.text
    return {
        str(each["server_id"]): each["can_add_to_toolset"] for each in response.json() if "can_add_to_toolset" in each
    }


@pytest.mark.parametrize("sees", [(), ("mcp.server.read",)], ids=["granted-servers", "every-server"])
def test_a_role_is_told_which_servers_it_may_add_and_the_save_agrees(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway], sees: tuple[str, ...]
) -> None:
    first, second = two_proxies
    remote: Final = saved_server(first, scenario, allow_all_keys=True)
    program, waiting = _program(first, scenario), saved_server(first, scenario)
    write_rows(
        'UPDATE "LiteLLM_MCPServerTable" SET approval_status = %s WHERE server_id = %s', ("pending_review", waiting)
    )
    every: Final = (remote, program, waiting)
    writer: Final = holder(scenario, *WRITE, *sees)

    marks: Final = _marks(second, writer)
    answers: Final = {
        each: second.request("POST", "/v1/mcp/toolset", {"toolset_name": _name(), "tools": [_tool(each)]}, key=writer)
        for each in every
    }
    made: Final = tuple(str(each.json()["toolset_id"]) for each in answers.values() if each.status_code == 201)
    scenario.cleanups.callback(
        write_rows, 'DELETE FROM "LiteLLM_MCPToolsetTable" WHERE toolset_id = ANY(%s)', (list(made),)
    )
    saves: Final = {each: answer.status_code for each, answer in answers.items()}

    assert saves == {remote: 201, program: 403, waiting: 403}
    assert marks[remote] is True
    assert {each: marks[each] for each in every if each in marks} == {
        each: saves[each] == 201 for each in every if each in marks
    }
    assert set(marks) >= ({remote, program} if sees else {remote})  # a waiting server is not listed


def test_only_a_role_that_changes_toolsets_is_told(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    saved_server(first, scenario)
    others: Final = (first.key, holder(scenario), holder(scenario, READ), holder(scenario, "mcp.server.read"))

    assert [_marks(second, key) for key in others] == [{}, {}, {}, {}]


def test_a_role_naming_more_servers_than_one_query_binds_is_refused(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, _ = two_proxies
    tools: Final = [{"server_id": f"no-such-{index}", "tool_name": "search"} for index in range(40_000)]

    response: Final = first.request(
        "POST", "/v1/mcp/toolset", {"toolset_name": _name(), "tools": tools}, key=holder(scenario, *WRITE)
    )

    assert response.status_code == 403, response.text


def test_an_entry_removed_while_a_role_edits_does_not_come_back(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    writer: Final = holder(scenario, *WRITE)
    program: Final = _program(first, scenario)
    toolset_id: Final = _created(first, scenario, first.key, tools=[_tool(program)])
    body: Final = {"toolset_id": toolset_id, "tools": [_tool(program)]}

    with ThreadPoolExecutor(1) as threads, psycopg.connect(os.environ["DATABASE_URL"]) as admin:
        admin.execute('SELECT 1 FROM "LiteLLM_MCPToolsetTable" WHERE toolset_id = %s FOR UPDATE', (toolset_id,))
        edit: Final = threads.submit(second.request, "PUT", "/v1/mcp/toolset", body, key=writer)
        deadline: Final = time.monotonic() + 30
        while not read_rows(WAITING, ()):
            assert time.monotonic() < deadline and not edit.done(), "the edit never waited for the row"
            time.sleep(0.05)
        admin.execute('UPDATE "LiteLLM_MCPToolsetTable" SET tools = %s WHERE toolset_id = %s', ("[]", toolset_id))
        admin.commit()
        answered: Final = edit.result(timeout=60)

    assert answered.status_code == 409, answered.text
    assert _entries(toolset_id) == []


@pytest.mark.parametrize(
    "method, path, body, status",
    [
        ("POST", "/v1/mcp/toolset", {}, 422),
        ("PUT", "/v1/mcp/toolset", {}, 422),
        ("GET", "/v1/mcp/toolset/no-such-toolset", None, 404),
    ],
    ids=["create-without-a-name", "edit-without-an-id", "read-an-unknown-one"],
)
def test_a_holder_gets_the_error_a_proxy_admin_gets(
    method: str,
    path: str,
    body: dict[str, object] | None,
    status: int,
    scenario: Scenario,
    two_proxies: tuple[Gateway, Gateway],
) -> None:
    first, _ = two_proxies

    by_role: Final = first.request(method, path, body, key=holder(scenario, READ, *WRITE))
    by_admin: Final = first.request(method, path, body)

    assert (by_role.status_code, by_role.json()) == (by_admin.status_code, by_admin.json())
    assert by_role.status_code == status, by_role.text
