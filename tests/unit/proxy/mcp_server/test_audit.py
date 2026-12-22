import json
from typing import Final

import pytest

import litellm
from litellm.proxy._types import LiteLLM_AuditLogs, UserAPIKeyAuth
from litellm.proxy.management_helpers import audit_logs
from litellm.proxy.management_helpers.audit_logs import drain_audit_tasks
from litellm.proxy.mcp_server.audit import audit_mcp_toolset_change
from litellm.types.mcp_server.mcp_toolset import MCPToolset, MCPToolsetTool

NAMES_OTHERS: Final = {"allow_litellm_changed_by_header": True}
BEFORE: Final = MCPToolset(toolset_id="set", toolset_name="search", description="old", updated_by="first")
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
        assert json.loads(row.before_value) == before.model_dump(mode="json", exclude_none=True)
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
