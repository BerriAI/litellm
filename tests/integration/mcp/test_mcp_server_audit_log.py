"""Creating, editing and deleting an MCP server each write one audit entry, and no entry holds a stored secret."""

import json
import os
import uuid
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import JSON_OBJECT, Gateway, eventually, string_value
from integration._support.database import read_rows
from integration._support.mcp import McpPeer, forget_mcp, mcp_peer
from integration._support.process import OwnedState, graceful_stop_seconds, owned_proxy, owned_proxy_process
from pydantic import JsonValue

OWNED_PROXY_TIMEOUT: Final = int(2 * graceful_stop_seconds() + 120)
_ENTRIES: Final = """SELECT action, changed_by, table_name, before_value, updated_values
FROM "LiteLLM_AuditLog" WHERE object_id = %s ORDER BY updated_at"""
_CANARIES: Final = ("canaryauth", "canaryheader", "canaryenv", "canaryquery", "canarylogo", "canaryrotated")


def _server_body(peer: McpPeer, alias: str) -> dict[str, JsonValue]:
    return {
        "server_name": alias,
        "alias": alias,
        "transport": "http",
        "url": f"{peer.url}?token=canaryquery",
        "auth_type": "api_key",
        "credentials": {"auth_value": "canaryauth"},
        "static_headers": {"X-Upstream": "canaryheader"},
        "env_vars": [{"name": "UPSTREAM", "value": "canaryenv", "scope": "global"}],
        "mcp_info": {"logo_url": "https://example.com/logo.png?sig=canarylogo"},
    }


def _entries(server_id: str, count: int) -> list[dict[str, JsonValue]]:
    return eventually(lambda: read_rows(_ENTRIES, (server_id,)), lambda rows: len(rows) == count, seconds=30)


def _document(value: JsonValue) -> dict[str, JsonValue]:
    return JSON_OBJECT.validate_python(json.loads(value) if isinstance(value, str) else value)


def _create(gateway: Gateway, path: str, body: dict[str, JsonValue], key: str | None = None) -> str:
    response: Final = gateway.client.post(path, json=body, headers={"x-litellm-api-key": key or gateway.key})
    assert response.status_code == 201, response.text
    return string_value(response.json()["server_id"])


@pytest.mark.timeout(OWNED_PROXY_TIMEOUT)
def test_each_server_change_writes_one_entry_without_stored_secrets(gateway: Gateway, tmp_path: Path) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: audit logs are an enterprise feature"
    with (
        owned_proxy_process(
            gateway,
            tmp_path,
            {
                "DATABASE_URL": os.environ["DATABASE_URL"],
                "LITELLM_STORE_AUDIT_LOGS": "true",
            },
            remove_environment=("DATABASE_URL_READ_REPLICA",),
        ) as owned,
        mcp_peer() as peer,
        owned.gateway.scenario() as scenario,
    ):
        candidate: Final = owned.gateway
        suffix: Final = uuid.uuid4().hex[:8]
        server_id: Final = _create(candidate, "/v1/mcp/server", _server_body(peer, "audited" + suffix))
        scenario.cleanups.callback(forget_mcp, candidate, server_id)
        edited: Final = candidate.request(
            "PUT",
            "/v1/mcp/server",
            {"server_id": server_id, "description": "edited", "credentials": {"auth_value": "canaryrotated"}},
        )
        assert edited.status_code == 202, edited.text
        pinned: Final = candidate.request("POST", f"/v1/mcp/server/{server_id}/pin")
        assert pinned.status_code == 200, pinned.text
        unpinned: Final = candidate.request("DELETE", f"/v1/mcp/server/{server_id}/pin")
        assert unpinned.status_code == 200, unpinned.text
        deleted: Final = candidate.request("DELETE", f"/v1/mcp/server/{server_id}")
        assert deleted.status_code == 202, deleted.text

        entries: Final = _entries(server_id, 5)
        assert [entry["action"] for entry in entries] == ["created", "updated", "updated", "updated", "deleted"]
        assert {entry["table_name"] for entry in entries} == {"LiteLLM_MCPServerTable"}
        assert all(entry["changed_by"] for entry in entries)
        created, edit, pin, _, removal = entries
        assert created["before_value"] in (None, {}, "null")
        assert _document(edit["before_value"]).get("description") is None
        assert _document(edit["updated_values"])["description"] == "edited"
        assert _document(edit["updated_values"])["changed_fields"] == ["credentials", "description"]
        assert _document(pin["updated_values"])["changed_fields"] == ["pinned_tools"]
        assert _document(removal["before_value"])["server_id"] == server_id
        stored: Final = json.dumps(entries, default=str)
        assert [canary for canary in _CANARIES if canary in stored] == []

        team: Final = scenario.team()
        team_key: Final = scenario.key(team_id=team)
        submitted: Final = _create(
            candidate, "/v1/mcp/server/register", _server_body(peer, "submitted" + suffix), team_key
        )
        scenario.cleanups.callback(forget_mcp, candidate, submitted)
        approved: Final = candidate.request("PUT", f"/v1/mcp/server/{submitted}/approve")
        assert approved.status_code == 200, approved.text
        rejected: Final = candidate.request("PUT", f"/v1/mcp/server/{submitted}/reject", {"review_notes": "no"})
        assert rejected.status_code == 200, rejected.text

        decisions: Final = _entries(submitted, 3)
        assert [entry["action"] for entry in decisions] == ["created", "updated", "updated"]
        assert _document(decisions[1]["before_value"])["approval_status"] == "pending_review"
        assert _document(decisions[1]["updated_values"])["approval_status"] == "active"
        assert _document(decisions[2]["updated_values"])["changed_fields"] == [
            "approval_status",
            "review_notes",
            "reviewed_at",
        ]
        assert [canary for canary in _CANARIES if canary in json.dumps(decisions, default=str)] == []

        imported: Final = candidate.post(
            "/v1/mcp/server/import",
            {"mcpServers": {"imported" + suffix: {"url": peer.url, "headers": {"X-Upstream": "canaryheader"}}}},
        )
        (entry,) = imported["imported"]
        imported_id: Final = string_value(JSON_OBJECT.validate_python(entry)["server_id"])
        scenario.cleanups.callback(forget_mcp, candidate, imported_id)
        (import_entry,) = _entries(imported_id, 1)
        assert import_entry["action"] == "created"
        assert "canaryheader" not in json.dumps(import_entry, default=str)


@pytest.mark.timeout(OWNED_PROXY_TIMEOUT)
def test_no_entry_is_written_while_audit_logs_are_off(gateway: Gateway, tmp_path: Path) -> None:
    with (
        owned_proxy(
            gateway, tmp_path, {"LITELLM_STORE_AUDIT_LOGS": "false"}, state=OwnedState.SHARED_WITH_WORKER
        ) as proxy,
        mcp_peer() as peer,
        proxy.scenario() as scenario,
    ):
        server_id: Final = _create(proxy, "/v1/mcp/server", _server_body(peer, "quiet" + uuid.uuid4().hex[:8]))
        scenario.cleanups.callback(forget_mcp, proxy, server_id)
        edited: Final = proxy.request("PUT", "/v1/mcp/server", {"server_id": server_id, "description": "edited"})
        assert edited.status_code == 202, edited.text
        deleted: Final = proxy.request("DELETE", f"/v1/mcp/server/{server_id}")
        assert deleted.status_code == 202, deleted.text
        assert read_rows(_ENTRIES, (server_id,)) == []
