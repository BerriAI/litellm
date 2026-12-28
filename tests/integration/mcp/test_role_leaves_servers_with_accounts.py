"""A server with accounts stays a proxy admin's: no role changes its connection, shares its tools, deletes or
approves it, and none
adds a server with accounts."""

import json
import os
import uuid
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import psycopg
import pytest
import yaml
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
from integration._support.process import OwnedState, owned_proxy
from integration._support.roles import roles_on

CREATE: Final = "mcp.server.create"
CONNECTION: Final = "mcp.server.connection.update"
LIMITS: Final = "mcp.server.limits.update"
DELETE: Final = "mcp.server.delete"
TOOLSETS: Final = ("mcp.toolset.read", "mcp.toolset.create", "mcp.toolset.update", "mcp.toolset.delete")
REVIEW: Final = ("mcp.submission.read", "mcp.submission.approve")
CHANGED_MEANWHILE: Final = "This server changed while you were editing it. Reload it and try again."
CHANGED_SUBMISSION: Final = "This submission was changed or decided already. Reload it and try again."
STATIC: Final = {"id": "build", "auth_type": "bearer_token"}
MACHINE: Final = {"id": "robot", "auth_type": "oauth2", "oauth2_flow": "client_credentials", "client_id": "stub"}
ADMINS_SET_ACCOUNTS: Final = {"detail": {"error": "Only a proxy admin can set additional_auth."}}
ADMINS_CHANGE_ACCOUNTS: Final = {
    "detail": {"error": "Only a proxy admin can change additional_auth. No role includes it."}
}
SENT_SETS: Final = {
    "static": [{**STATIC, "authentication_token": "stub"}],
    "machine": [{**MACHINE, "client_secret": "stub", "token_url": "https://example.com/token"}],
    "emptied": [],
}
WAITING_FOR_A_SERVER_ROW: Final = """
SELECT pid FROM pg_stat_activity
WHERE datname = current_database() AND wait_event_type = 'Lock' AND query LIKE '%%LiteLLM_MCPServerTable%%'
"""
SAVE: Final = (
    "UPDATE \"LiteLLM_MCPServerTable\" SET additional_auth = %s::jsonb, updated_at = NOW() AT TIME ZONE 'UTC' "
    "WHERE server_id = %s"
)
# What the column holds, and whether that counts as having accounts.
STORED_SETS: Final = {
    "static": (json.dumps([STATIC]), True),
    "machine": (json.dumps([MACHINE]), True),
    "wrong shape": ('{"id": "build"}', True),
    "emptied": ("[]", False),
    "json null": ("null", False),
    "never set": (None, False),
}


@pytest.fixture(scope="module")
def two_proxies(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Gateway, Gateway]]:
    yield from two_role_proxies(session_gateway, tmp_path_factory)


def _store(server_id: str, kind: str) -> bool:
    column, has_accounts = STORED_SETS[kind]
    if column is not None:
        write_rows(SAVE, (column, server_id))
    return has_accounts


def _submitted(proxy: Gateway, scenario: Scenario) -> str:
    submitter: Final = person(scenario)
    team: Final = scenario.team(members_with_roles=[{"role": "user", "user_id": submitter}])
    name: Final = f"submitted_{uuid.uuid4().hex[:12]}"
    body: Final = {"server_name": name, "alias": name, "url": "https://example.com/mcp", "transport": "http"}
    response: Final = proxy.request(
        "POST", "/v1/mcp/server/register", body, key=scenario.key(team_id=team, user_id=submitter)
    )
    assert response.status_code == 201, response.text
    server_id: Final = str(response.json()["server_id"])
    scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/mcp/server/{server_id}")
    return server_id


def _add_to_toolset(proxy: Gateway, scenario: Scenario, key: str, server_id: str) -> tuple[int, object]:
    body: Final = {
        "toolset_name": f"accounts_{uuid.uuid4().hex[:12]}",
        "tools": [{"server_id": server_id, "tool_name": "search"}],
    }
    response: Final = proxy.request("POST", "/v1/mcp/toolset", body, key=key)
    if response.status_code != 201:
        return response.status_code, response.json()
    scenario.cleanups.callback(
        write_rows,
        'DELETE FROM "LiteLLM_MCPToolsetTable" WHERE toolset_id = %s',
        (response.json()["toolset_id"],),
    )
    return 201, None


def _closed(server_id: str) -> dict[str, object]:
    return {"detail": {"error": f"Only a proxy admin can add a tool of MCP server '{server_id}' to a toolset."}}


def _approve(proxy: Gateway, key: str, server_id: str, seen: object) -> tuple[int, object]:
    response: Final = proxy.client.put(
        f"/v1/mcp/server/{server_id}/approve",
        params={"expected_updated_at": str(seen)},
        headers={"Authorization": f"Bearer {key}"},
    )
    return response.status_code, response.json()


def _seen(proxy: Gateway, key: str, server_id: str) -> object:
    response: Final = proxy.request("GET", "/v1/mcp/server/submissions", key=key)
    assert response.status_code == 200, response.text
    (item,) = [each for each in response.json()["items"] if each["server_id"] == server_id]
    return item["updated_at"]


@pytest.mark.parametrize("kind", STORED_SETS)
def test_only_an_admin_changes_the_tools_of_a_server_with_accounts(
    kind: str, scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = saved_server(first, scenario)
    has_accounts: Final = _store(server_id, kind)
    key: Final = holder(scenario, CONNECTION, LIMITS)
    before: Final = stored_rows(server_id)

    edited: Final = second.request(
        "PUT", "/v1/mcp/server", {"server_id": server_id, "allowed_tools": ["search"]}, key=key
    )
    after: Final = stored_rows(server_id)
    limited: Final = second.request("PUT", "/v1/mcp/server", {"server_id": server_id, "rpm": 7}, key=key)

    if has_accounts:
        assert (edited.status_code, edited.json()) == (403, ADMIN_ONLY), edited.text
        assert after == before
    else:
        assert edited.status_code == 202, edited.text
    assert limited.status_code == 202, limited.text


@pytest.mark.parametrize("kind", STORED_SETS)
def test_only_an_admin_adds_a_server_with_accounts_to_a_toolset(
    kind: str, scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = saved_server(first, scenario)
    has_accounts: Final = _store(server_id, kind)

    added: Final = _add_to_toolset(second, scenario, holder(scenario, *TOOLSETS), server_id)

    assert added == ((403, _closed(server_id)) if has_accounts else (201, None))


@pytest.mark.parametrize("kind", STORED_SETS)
def test_only_an_admin_deletes_a_server_with_accounts(
    kind: str, scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = saved_server(first, scenario)
    has_accounts: Final = _store(server_id, kind)

    deleted: Final = second.request("DELETE", f"/v1/mcp/server/{server_id}", key=holder(scenario, DELETE))

    if has_accounts:
        assert (deleted.status_code, deleted.json()) == (403, ADMIN_ONLY), deleted.text
        assert len(stored_rows(server_id)) == 1
    else:
        assert deleted.status_code == 202, deleted.text
        assert stored_rows(server_id) == []


@pytest.mark.parametrize("kind", STORED_SETS)
def test_only_an_admin_approves_a_submission_with_accounts(
    kind: str, scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    has_accounts: Final = _store(server_id, kind)
    reviewer: Final = holder(scenario, *REVIEW)
    before: Final = stored_rows(server_id)
    seen: Final = _seen(second, reviewer, server_id)

    status, decided = _approve(second, reviewer, server_id, seen)

    if has_accounts:
        assert (status, decided) == (403, ADMIN_ONLY)
        assert stored_rows(server_id) == before
        rejected: Final = second.client.put(
            f"/v1/mcp/server/{server_id}/reject",
            params={"expected_updated_at": str(seen)},
            json={},
            headers={"Authorization": f"Bearer {reviewer}"},
        )
        assert rejected.status_code == 200, rejected.text
    else:
        assert status == 200, decided


@contextmanager
def _accounts_saved_meanwhile(server_id: str) -> Iterator[list[Future[object]]]:
    """Holds the server's row while the caller's request reads it, then saves an account before its write goes on."""
    requests: Final[list[Future[object]]] = []
    with psycopg.connect(os.environ["DATABASE_URL"]) as admin:
        admin.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', (server_id,))
        yield requests
        eventually(lambda: read_rows(WAITING_FOR_A_SERVER_ROW, ()), bool, seconds=8)
        admin.execute(SAVE, (json.dumps([MACHINE]), server_id))


def test_accounts_saved_while_a_role_edits_answer_409(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    server_id: Final = saved_server(first, scenario)
    key: Final = holder(scenario, CONNECTION)
    sent: Final = {"server_id": server_id, "allowed_tools": ["search"]}

    with ThreadPoolExecutor(max_workers=1) as pool:
        with _accounts_saved_meanwhile(server_id) as requests:
            requests.append(pool.submit(second.request, "PUT", "/v1/mcp/server", sent, key=key))
        response: Final = requests[0].result()

    assert (response.status_code, response.json()) == (409, {"detail": {"error": CHANGED_MEANWHILE}})
    assert stored_rows(server_id)[0]["allowed_tools"] == []


def test_accounts_saved_while_a_reviewer_approves_answer_409(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    reviewer: Final = holder(scenario, *REVIEW)
    seen: Final = _seen(second, reviewer, server_id)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with _accounts_saved_meanwhile(server_id) as requests:
            requests.append(pool.submit(_approve, second, reviewer, server_id, seen))
        response: Final = requests[0].result()

    assert response == (409, {"detail": {"error": CHANGED_SUBMISSION}})
    assert stored_rows(server_id)[0]["approval_status"] == "pending_review"


def test_a_role_adds_no_tool_of_a_config_server_with_accounts(
    scenario: Scenario, session_gateway: Gateway, tmp_path: Path
) -> None:
    signs_in_people: Final = {
        "url": "https://upstream.invalid/mcp",
        "transport": "http",
        "auth_type": "oauth2",
        "oauth2_flow": "authorization_code",
        "authorization_url": "https://issuer.invalid/authorize",
        "token_url": "https://issuer.invalid/token",
    }
    account: Final = {**MACHINE, "client_secret": "stub-secret", "token_url": "https://issuer.invalid/token"}
    servers: Final = {
        "with_account": {**signs_in_people, "server_id": "with-account", "additional_auth": [account]},
        "without_account": {**signs_in_people, "server_id": "without-account"},
    }
    defaults: Final = yaml.safe_load((Path(__file__).parents[1] / "proxy_config.yaml").read_text())
    config: Final = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({**defaults, "mcp_servers": servers}))

    with owned_proxy(
        session_gateway, tmp_path, {}, config=roles_on(tmp_path, config), state=OwnedState.SHARED_WITH_WORKER
    ) as proxy:
        key: Final = holder(scenario, *TOOLSETS)
        refused: Final = _add_to_toolset(proxy, scenario, key, "with-account")
        allowed: Final = _add_to_toolset(proxy, scenario, key, "without-account")

    assert refused == (403, _closed("with-account"))
    assert allowed == (201, None)


def _new_server() -> dict[str, object]:
    name: Final = f"adds_{uuid.uuid4().hex[:12]}"
    return {"server_name": name, "alias": name, "url": "https://example.com/mcp", "transport": "http"}


def _remove_named(proxy: Gateway, scenario: Scenario, name: object) -> list[str]:
    rows: Final = read_rows('SELECT server_id FROM "LiteLLM_MCPServerTable" WHERE server_name = %s', (name,))
    server_ids: Final = [str(row["server_id"]) for row in rows]
    for server_id in server_ids:
        scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/mcp/server/{server_id}")
    return server_ids


@pytest.mark.parametrize("sent", SENT_SETS)
def test_a_role_adds_a_server_only_without_accounts(
    sent: str, scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, _ = two_proxies
    key: Final = holder(scenario, CREATE, CONNECTION)
    body: Final = _new_server()

    refused: Final = first.request("POST", "/v1/mcp/server", {**body, "additional_auth": SENT_SETS[sent]}, key=key)
    saved: Final = _remove_named(first, scenario, body["server_name"])
    added: Final = first.request("POST", "/v1/mcp/server", body, key=key)
    (server_id,) = _remove_named(first, scenario, body["server_name"])
    edited: Final = first.request(
        "PUT", "/v1/mcp/server", {"server_id": server_id, "additional_auth": SENT_SETS[sent]}, key=key
    )

    assert (refused.status_code, refused.json()) == (403, ADMINS_SET_ACCOUNTS), refused.text
    assert saved == []
    assert added.status_code == 201, added.text
    assert (edited.status_code, edited.json()) == (403, ADMINS_CHANGE_ACCOUNTS), edited.text


@pytest.mark.parametrize("path", ("/v1/mcp/server/import", "/mcp-rest/test/connection", "/mcp-rest/test/tools/list"))
def test_a_role_sends_no_accounts_to_an_import_or_a_test(
    path: str, scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, _ = two_proxies
    server: Final = {**_new_server(), "additional_auth": SENT_SETS["static"]}
    body: Final = {"mcpServers": {server["server_name"]: server}} if path.endswith("import") else server

    refused: Final = first.request("POST", path, body, key=holder(scenario, CREATE))

    assert refused.status_code == 400, refused.text
    assert "POST or PUT /v1/mcp/server" in refused.text
    assert _remove_named(first, scenario, server["server_name"]) == []
