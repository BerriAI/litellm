"""What `mcp.audit.read` shows of the audit log, which also holds everyone else's changes."""

import json
import uuid
from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration._support.database import write_rows
from integration._support.mcp_roles import holder, two_role_proxies

AUDIT: Final = "mcp.audit.read"
SETTINGS: Final = "mcp.server.config.read"
KEY: Final = "zq-hash-of-a-key"
INSERT: Final = (
    'INSERT INTO "LiteLLM_AuditLog" (id, changed_by, changed_by_api_key, action, table_name, object_id, '
    "before_value, updated_values) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)"
)
SERVER: Final = {
    "server_id": "s",
    "server_name": "srv",
    "url": "https://zq-host.example.com",
    "alias": "zq-host.example.com",
    "submitted_by": KEY,
}


@pytest.fixture(scope="module")
def two_proxies(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Gateway, Gateway]]:
    yield from two_role_proxies(session_gateway, tmp_path_factory)


def _entry(scenario: Scenario, table: str, object_id: str, changed_by: str = "someone") -> str:
    entry_id: Final = f"audit-{uuid.uuid4().hex}"
    value: Final = json.dumps(SERVER)
    write_rows(INSERT, (entry_id, changed_by, KEY, "updated", table, object_id, value, value))
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_AuditLog" WHERE id = %s', (entry_id,))
    return entry_id


def test_a_holder_reads_the_mcp_entries_and_no_others(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    object_id: Final = f"object-{uuid.uuid4().hex}"
    server: Final = _entry(scenario, "LiteLLM_MCPServerTable", object_id)
    toolset: Final = _entry(scenario, "LiteLLM_MCPToolsetTable", object_id, changed_by=KEY)
    others: Final = tuple(
        _entry(scenario, table, object_id) for table in ("LiteLLM_UserTable", "LiteLLM_VerificationToken")
    )
    auditor, inspector = holder(scenario, AUDIT), holder(scenario, AUDIT, SETTINGS)

    listed: Final = second.request("GET", "/audit", params={"object_id": object_id}, key=auditor)
    by_id: Final = [second.request("GET", f"/audit/{each}", key=auditor) for each in (server, *others)]
    by_table: Final = second.request(
        "GET", "/audit", params={"object_id": object_id, "table_name": "LiteLLM_UserTable"}, key=auditor
    )
    by_key: Final = second.request("GET", "/audit", params={"search": KEY}, key=auditor)
    by_author: Final = second.request("GET", "/audit", params={"changed_by": KEY}, key=auditor)
    refused: Final = [
        second.request("GET", "/audit", params={name: value}, key=auditor)
        for name, value in (("changed_by_api_key", KEY), ("sort_by", "changed_by_api_key"))
    ]
    with_settings: Final = second.request("GET", f"/audit/{server}", key=inspector)
    nobody: Final = second.request("GET", "/audit", key=holder(scenario))

    assert listed.status_code == 200, listed.text
    assert {each["id"] for each in listed.json()["audit_logs"]} == {server, toolset}
    assert listed.json()["total"] == 2
    assert KEY not in listed.text and "zq-host" not in listed.text
    assert [response.status_code for response in by_id] == [200, 404, 404]
    assert KEY not in by_id[0].text and "zq-host" not in by_id[0].text
    assert by_id[0].json()["updated_values"] == {"server_id": "s", "server_name": "srv", "submitted_by": "[hidden]"}
    assert (by_table.json()["audit_logs"], by_key.json()["audit_logs"]) == ([], [])
    assert by_author.json()["audit_logs"] == []
    assert [response.status_code for response in refused] == [403, 403]
    assert with_settings.json()["updated_values"]["url"] == SERVER["url"]
    assert KEY not in with_settings.text
    assert nobody.status_code == 401, nobody.text


def test_a_view_only_admin_still_reads_every_entry_whole(
    gateway: Gateway, scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    _, second = two_proxies
    object_id: Final = f"object-{uuid.uuid4().hex}"
    entry: Final = _entry(scenario, "LiteLLM_UserTable", object_id)
    viewer: Final = holder(scenario, AUDIT, user_role="proxy_admin_viewer")

    today: Final = gateway.request("GET", f"/audit/{entry}", key=viewer)
    with_roles: Final = second.request("GET", f"/audit/{entry}", key=viewer)

    assert today.status_code == 200, today.text
    assert (with_roles.status_code, with_roles.json()) == (200, today.json())
    assert with_roles.json()["changed_by_api_key"] == KEY
