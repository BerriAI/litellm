import json
from typing import Final

import pytest

import litellm
from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import LiteLLM_AuditLogs, UserAPIKeyAuth
from litellm.proxy.management_helpers import audit_logs
from litellm.proxy.management_helpers.audit_logs import drain_audit_tasks
from litellm.proxy.mcp_server.audit import audit_mcp_server, audit_mcp_toolset_change
from litellm.proxy.mcp_server.auth_profile_store import ReplacedProfiles
from litellm.proxy.mcp_server.db import AccountsWrite
from litellm.types.mcp_server.mcp_toolset import MCPToolset, MCPToolsetTool
from tests.unit.proxy.management.roles.role_switch import switch_roles

NAMES_OTHERS: Final = {"allow_litellm_changed_by_header": True}
BEFORE: Final = MCPToolset(toolset_id="set", toolset_name="search", description="old", updated_by="first")
BEFORE_RECORDED: Final = {
    "toolset_id": "set",
    "toolset_name": "search",
    "description": "old",
    "tools": [],
    "updated_by": "first",
}
AFTER: Final = MCPToolset(
    toolset_id="set",
    toolset_name="search",
    tools=[MCPToolsetTool(server_id="server", tool_name="find")],
    updated_by="second",
)


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> list[LiteLLM_AuditLogs]:
    written: Final[list[LiteLLM_AuditLogs]] = []

    async def record(request_data: LiteLLM_AuditLogs) -> None:
        written.append(request_data)

    monkeypatch.setattr(audit_logs, "create_audit_log_for_update", record)
    monkeypatch.setattr(litellm, "store_audit_logs", True)
    return written


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action, before, after, changed",
    [
        ("created", None, AFTER, None),
        ("updated", BEFORE, AFTER, ["description", "tools"]),
        ("deleted", BEFORE, None, None),
    ],
)
async def test_a_toolset_change_writes_what_was_there_and_what_is_there_now(
    rows: list[LiteLLM_AuditLogs],
    action: str,
    before: MCPToolset | None,
    after: MCPToolset | None,
    changed: list[str] | None,
) -> None:
    audit_mcp_toolset_change(action, UserAPIKeyAuth(user_id="someone"), before=before, after=after)
    await drain_audit_tasks()

    (row,) = rows
    assert (row.action, row.table_name.value, row.object_id) == (action, "LiteLLM_MCPToolsetTable", "set")
    assert (row.before_value is None, row.updated_values is None) == (before is None, after is None)
    if before is not None:
        assert json.loads(row.before_value) == BEFORE_RECORDED
    if after is not None:
        assert json.loads(row.updated_values).get("changed_fields") == changed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller, author",
    [
        (UserAPIKeyAuth(team_id="team", metadata=NAMES_OTHERS), "team"),
        (UserAPIKeyAuth(user_id="someone", team_id="team", metadata=NAMES_OTHERS), "someone"),
        (UserAPIKeyAuth(user_id="admin", user_role="proxy_admin", metadata=NAMES_OTHERS), "named-in-header"),
    ],
    ids=["team_key", "person", "proxy_admin"],
)
async def test_a_row_names_who_made_the_change(
    rows: list[LiteLLM_AuditLogs], caller: UserAPIKeyAuth, author: str
) -> None:
    audit_mcp_toolset_change("created", caller, after=AFTER, changed_by="named-in-header")
    await drain_audit_tasks()
    assert rows[0].changed_by == author


@pytest.mark.asyncio
async def test_nothing_is_written_with_audit_logging_off(
    rows: list[LiteLLM_AuditLogs], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "store_audit_logs", False)
    audit_mcp_toolset_change("created", UserAPIKeyAuth(user_id="someone"), after=AFTER)
    await drain_audit_tasks()
    assert rows == []


def _server(secret: str, description: str) -> LiteLLM_MCPServerTable:
    return LiteLLM_MCPServerTable(
        server_id="server",
        transport="http",
        description=description,
        url=f"https://user:{secret}@host.example/{secret}?key={secret}",
        source_url=f"https://host.example/?key={secret}",
        credentials={"auth_value": secret},
        static_headers={"X-Upstream": secret},
        env={"TOKEN": secret},
        env_vars=[{"name": "UPSTREAM", "value": secret, "scope": "global"}],
        args=[secret],
        health_check_error=secret,
        mcp_info={"server_name": "shown", "logo_url": f"https://host.example/?key={secret}"},
    )


@pytest.mark.asyncio
async def test_a_server_entry_names_what_changed_and_holds_no_stored_secret(
    rows: list[LiteLLM_AuditLogs], monkeypatch: pytest.MonkeyPatch
) -> None:
    switch_roles(monkeypatch, True)
    record: Final = audit_mcp_server("updated", UserAPIKeyAuth(user_id="someone"))
    assert record is not None
    record("server", _server("planted-old", "old"), _server("planted-new", "new"))
    await drain_audit_tasks()

    (row,) = rows
    assert (row.action, row.table_name.value, row.object_id) == ("updated", "LiteLLM_MCPServerTable", "server")
    assert json.loads(row.updated_values)["changed_fields"] == [
        "args",
        "credentials",
        "description",
        "env",
        "env_vars",
        "mcp_info",
        "source_url",
        "static_headers",
        "url",
    ]
    assert json.loads(row.before_value)["url"] == "https://host.example"
    assert "planted" not in row.before_value + row.updated_values


@pytest.mark.asyncio
async def test_a_server_entry_holds_no_account(rows: list[LiteLLM_AuditLogs], monkeypatch: pytest.MonkeyPatch) -> None:
    switch_roles(monkeypatch, True)
    sent: Final = [{"id": "planted-account", "auth_type": "bearer_token", "token": "planted-token"}]
    write: Final = AccountsWrite(sent, saved=[ReplacedProfiles(changed=True)])
    record: Final = audit_mcp_server("updated", UserAPIKeyAuth(user_id="someone"), accounts=write)
    assert record is not None
    server: Final = LiteLLM_MCPServerTable.model_validate(
        {
            "server_id": "server",
            "transport": "http",
            "auth_profiles": ({"id": "planted-account", "auth_type": "bearer_token"},),
        }
    )
    record("server", server, server.model_copy(update={"description": "new"}))
    await drain_audit_tasks()

    (row,) = rows
    assert json.loads(row.updated_values)["changed_fields"] == ["auth_profiles", "description"]
    assert "planted" not in row.before_value + row.updated_values


@pytest.mark.asyncio
async def test_a_created_server_entry_says_its_accounts_were_set(
    rows: list[LiteLLM_AuditLogs], monkeypatch: pytest.MonkeyPatch
) -> None:
    switch_roles(monkeypatch, True)
    sent: Final = [{"id": "planted-account", "auth_type": "bearer_token", "token": "planted-token"}]
    write: Final = AccountsWrite(sent, saved=[ReplacedProfiles(changed=True)])
    record: Final = audit_mcp_server("created", UserAPIKeyAuth(user_id="someone"), accounts=write)
    assert record is not None
    record("server", None, LiteLLM_MCPServerTable(server_id="server", transport="http"))
    await drain_audit_tasks()

    (row,) = rows
    assert json.loads(row.updated_values)["changed_fields"] == ["auth_profiles"]
    assert "planted" not in row.updated_values


def test_an_accounts_write_prints_no_secret() -> None:
    write: Final = AccountsWrite([{"id": "build", "auth_type": "bearer_token", "token": "planted-token"}])
    assert "planted" not in repr(write)


def _stdio_server(revision: str) -> LiteLLM_MCPServerTable:
    return LiteLLM_MCPServerTable(
        server_id="server",
        transport="stdio",
        description="same",
        command=f"run-{revision}",
        args=[f"--{revision}"],
        env={"TOKEN": revision},
        mcp_info={"logo_url": "https://example.com/logo.png"},
    )


@pytest.mark.asyncio
async def test_a_server_entry_leaves_out_what_it_cannot_show_truthfully(
    rows: list[LiteLLM_AuditLogs], monkeypatch: pytest.MonkeyPatch
) -> None:
    switch_roles(monkeypatch, True)
    record: Final = audit_mcp_server("updated", UserAPIKeyAuth(user_id="someone"))
    assert record is not None
    record("server", _stdio_server("old"), _stdio_server("new"))
    await drain_audit_tasks()

    (row,) = rows
    before, after = json.loads(row.before_value), json.loads(row.updated_values)
    assert after.pop("changed_fields") == ["args", "command", "env"]
    for entry in (before, after):
        assert entry["transport"] == "stdio"
        assert not {"command", "args", "env", "credentials", "teams", "mcp_info"} & entry.keys()


@pytest.mark.parametrize(("released", "audit_logs"), [(None, True), ("false", True), ("true", False), (None, False)])
def test_a_server_write_is_given_nothing_to_report_to(
    rows: list[LiteLLM_AuditLogs], monkeypatch: pytest.MonkeyPatch, released: str | None, audit_logs: bool
) -> None:
    monkeypatch.setattr(litellm, "store_audit_logs", audit_logs)
    if released is None:
        switch_roles(monkeypatch, None)
    else:
        switch_roles(monkeypatch, released)
    assert audit_mcp_server("updated", UserAPIKeyAuth(user_id="someone")) is None


@pytest.mark.asyncio
async def test_an_entry_leaves_out_an_address_saved_as_a_name(
    rows: list[LiteLLM_AuditLogs], monkeypatch: pytest.MonkeyPatch
) -> None:
    switch_roles(monkeypatch, True)
    address: Final = "https://mcp.example.com/zq-path"
    server: Final = LiteLLM_MCPServerTable(
        server_id="s",
        server_name="mcp.example.com/zq-path",
        alias=address,
        transport="http",
        url=address,
        mcp_info={"server_name": address},
    )
    record: Final = audit_mcp_server("created", UserAPIKeyAuth(user_id="someone"))
    assert record is not None

    record("s", None, server)
    await drain_audit_tasks()

    (row,) = rows
    assert "zq-path" not in row.updated_values
    assert json.loads(row.updated_values)["mcp_info"] == {"server_name": "s"}
