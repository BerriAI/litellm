"""What `mcp.server.delete` may remove, and what stays for a proxy admin."""

import os
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import psycopg
import pytest
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import read_rows, write_rows
from integration._support.mcp_roles import (
    ADMIN_ONLY,
    holder,
    person,
    saved_server,
    stored_rows,
    two_role_proxies,
)

DELETE: Final = "mcp.server.delete"
GRANTED: Final = 'SELECT access_mcp_server_ids AS ids FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = %s'
WAITING_FOR_A_SERVER_ROW: Final = """
SELECT pid FROM pg_stat_activity
WHERE datname = current_database() AND wait_event_type = 'Lock' AND query LIKE '%%LiteLLM_MCPServerTable%%'
"""
REFUSED: Final = {
    "error": "Call not allowed to delete MCP server. User is not a proxy admin. route=DELETE /v1/mcp/server"
}


@pytest.fixture(scope="module")
def two_proxies(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Gateway, Gateway]]:
    yield from two_role_proxies(session_gateway, tmp_path_factory)


def _access_group(proxy: Gateway, scenario: Scenario, server_id: str) -> str:
    response: Final = proxy.request(
        "POST",
        "/v1/access_group",
        {"access_group_name": f"deletes-{uuid.uuid4().hex}", "access_mcp_server_ids": [server_id]},
    )
    assert response.status_code == 201, response.text
    group_id: Final = str(response.json()["access_group_id"])
    scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/access_group/{group_id}")
    return group_id


def _granted(group_id: str) -> list[str]:
    (row,) = read_rows(GRANTED, (group_id,))
    ids: Final = row["ids"]
    assert isinstance(ids, list)
    return [str(each) for each in ids]


def test_a_holder_deletes_a_remote_server_and_its_grants(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = saved_server(first, scenario)
    group_id: Final = _access_group(first, scenario, server_id)
    user_id: Final = person(scenario, DELETE)
    own_key: Final = scenario.key(user_id=user_id)
    nobody: Final = holder(scenario)

    without_role: Final = second.request("DELETE", f"/v1/mcp/server/{server_id}", key=nobody)
    not_signed_in: Final = second.request("DELETE", f"/v1/mcp/server/{server_id}", key=own_key)
    kept: Final = (len(stored_rows(server_id)), _granted(group_id))
    signed: Final = holder(scenario, DELETE)
    deleted: Final = second.request("DELETE", f"/v1/mcp/server/{server_id}", key=signed)
    again: Final = second.request("DELETE", f"/v1/mcp/server/{server_id}", key=signed)

    assert (without_role.status_code, without_role.json()["detail"]) == (403, REFUSED)
    assert not_signed_in.status_code == 403, not_signed_in.text
    assert kept == (1, [server_id])
    assert deleted.status_code == 202, deleted.text
    assert stored_rows(server_id) == [] and server_id not in _granted(group_id)
    assert again.status_code == 404, again.text


def test_a_server_that_acts_as_the_gateway_is_kept_with_its_grants(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = saved_server(first, scenario)
    group_id: Final = _access_group(first, scenario, server_id)
    write_rows('UPDATE "LiteLLM_MCPServerTable" SET auth_type = %s WHERE server_id = %s', ("aws_sigv4", server_id))

    refused: Final = second.request("DELETE", f"/v1/mcp/server/{server_id}", key=holder(scenario, DELETE))
    kept: Final = (len(stored_rows(server_id)), _granted(group_id))
    by_admin: Final = second.request("DELETE", f"/v1/mcp/server/{server_id}")

    assert (refused.status_code, refused.json()) == (403, ADMIN_ONLY)
    assert kept == (1, [server_id])
    assert by_admin.status_code == 202, by_admin.text
    assert stored_rows(server_id) == [] and server_id not in _granted(group_id)


def test_a_delete_judges_the_server_as_an_edit_in_flight_leaves_it(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = saved_server(first, scenario)
    group_id: Final = _access_group(first, scenario, server_id)
    key: Final = holder(scenario, DELETE)

    with ThreadPoolExecutor(max_workers=1) as background:
        with psycopg.connect(os.environ["DATABASE_URL"]) as edit:
            edit.execute(
                'UPDATE "LiteLLM_MCPServerTable" SET auth_type = %s WHERE server_id = %s', ("aws_sigv4", server_id)
            )
            deleting: Final = background.submit(second.request, "DELETE", f"/v1/mcp/server/{server_id}", key=key)
            eventually(lambda: read_rows(WAITING_FOR_A_SERVER_ROW, ()), bool, seconds=4)
        refused: Final = deleting.result()

    assert refused.status_code == 403, f"{refused.status_code} {refused.text}"
    assert refused.json() == ADMIN_ONLY
    assert (len(stored_rows(server_id)), _granted(group_id)) == (1, [server_id])


def test_overlapping_deletes_by_an_admin_both_succeed(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    server_id: Final = saved_server(first, scenario)

    with ThreadPoolExecutor(max_workers=2) as background:
        with psycopg.connect(os.environ["DATABASE_URL"]) as held:
            held.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', (server_id,))
            deleting: Final = [
                background.submit(proxy.request, "DELETE", f"/v1/mcp/server/{server_id}") for proxy in (first, second)
            ]
            eventually(lambda: read_rows(WAITING_FOR_A_SERVER_ROW, ()), lambda rows: len(rows) == 2, seconds=4)
        answers: Final = [each.result() for each in deleting]

    assert [each.status_code for each in answers] == [202, 202], [each.text for each in answers]
    assert stored_rows(server_id) == []


def test_with_roles_off_a_role_deletes_nothing(gateway: Gateway, scenario: Scenario) -> None:
    server_id: Final = saved_server(gateway, scenario)

    refused: Final = gateway.request("DELETE", f"/v1/mcp/server/{server_id}", key=holder(scenario, DELETE))
    kept: Final = len(stored_rows(server_id))
    by_admin: Final = gateway.request("DELETE", f"/v1/mcp/server/{server_id}")

    assert (refused.status_code, refused.json()["detail"], kept) == (403, REFUSED, 1)
    assert by_admin.status_code == 202, by_admin.text


def test_a_holder_gets_the_admins_answer_for_an_unknown_server(
    two_proxies: tuple[Gateway, Gateway], scenario: Scenario
) -> None:
    _, second = two_proxies
    path: Final = f"/v1/mcp/server/{uuid.uuid4().hex}"

    by_holder: Final = second.request("DELETE", path, key=holder(scenario, DELETE))
    by_admin: Final = second.request("DELETE", path)

    assert (by_holder.status_code, by_holder.json()) == (by_admin.status_code, by_admin.json())
    assert by_admin.status_code == 404, by_admin.text
