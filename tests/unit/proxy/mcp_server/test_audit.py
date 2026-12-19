import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

import litellm
from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import LiteLLM_AuditLogs, UserAPIKeyAuth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.management_endpoints.mcp_management_endpoints import _toolset_before_change
from litellm.proxy.management_helpers import audit_logs
from litellm.proxy.mcp_server.audit import audit_mcp_server_change
from litellm.proxy.mcp_server.db import readable_mcp_server

NAMES_OTHERS: Final = {"allow_litellm_changed_by_header": True}


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> list[LiteLLM_AuditLogs]:
    written: Final[list[LiteLLM_AuditLogs]] = []

    async def record(request_data: LiteLLM_AuditLogs) -> None:
        written.append(request_data)

    monkeypatch.setattr(audit_logs, "create_audit_log_for_update", record)
    monkeypatch.setattr(litellm, "store_audit_logs", True)
    monkeypatch.setenv("LITELLM_SALT_KEY", "audit-test-salt")
    return written


def _server(secret: str) -> LiteLLM_MCPServerTable:
    credentials: Final = {"auth_value": encrypt_value_helper(secret)}
    return LiteLLM_MCPServerTable(server_id="server", transport="http", credentials=credentials)


@pytest.mark.asyncio
@pytest.mark.parametrize("saved, changed", [("first", []), ("second", ["credentials"])])
async def test_a_credential_counts_as_changed_only_when_its_value_changes(
    rows: list[LiteLLM_AuditLogs], saved: str, changed: list[str]
) -> None:
    before, after = _server("first"), _server(saved)
    assert before.credentials != after.credentials
    await audit_mcp_server_change("updated", "server", UserAPIKeyAuth(user_id="someone"), before=before, after=after)
    values: Final = json.loads(rows[0].updated_values)
    assert (values["changed_fields"], "credentials" in values) == (changed, False)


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
    await audit_mcp_server_change("created", "server", caller, after=_server("first"), changed_by="named-in-header")
    assert rows[0].changed_by == author


@pytest.mark.parametrize("stored", [{"events": {"enabled": "not a flag"}}, {"args": 7}], ids=str)
def test_a_deleted_row_that_cannot_be_read_back_is_none_rather_than_an_error(stored: dict[str, object]) -> None:
    class Row:
        server_id: Final = "server"

        def model_dump(self) -> dict[str, object]:
            return {"server_id": "server", "transport": "http", **stored}

    assert readable_mcp_server(Row()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("audited", [True, False])
async def test_an_unreadable_toolset_never_stops_its_update(monkeypatch: pytest.MonkeyPatch, audited: bool) -> None:
    table: Final = AsyncMock()
    table.find_unique.side_effect = ValueError("stored tools are not a list")
    client: Final = MagicMock()
    client.db.litellm_mcptoolsettable = table
    monkeypatch.setattr(litellm, "store_audit_logs", audited)
    assert await _toolset_before_change(client, "ts-1") is None
    assert table.find_unique.await_count == int(audited)
