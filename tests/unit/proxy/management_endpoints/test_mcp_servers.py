from contextlib import nullcontext
from datetime import datetime
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from litellm.proxy._types import (
    LiteLLM_MCPServerTable,
    LitellmUserRoles,
    MCPTransport,
    NewMCPServerRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.management_endpoints import mcp_management_endpoints as mgmt_endpoints
from litellm.proxy.management_endpoints.mcp_management_endpoints import (
    _redact_mcp_credentials,
    does_mcp_server_exist,
    raise_mcp_write_failure,
    validate_and_normalize_mcp_server_payload,
)
from litellm.proxy.mcp_server.db import McpIdentifierConflict
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.mcp_server.utils import validate_mcp_server_name
from litellm.types.mcp_server.mcp_server_manager import MCPServer


@pytest.mark.asyncio
@pytest.mark.parametrize("approval_status", ["pending_review", "rejected"])
async def test_mcp_availability_updates_yaml_when_a_database_row_is_not_in_the_catalog(
    approval_status: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager: Final = MCPServerManager()
    server: Final = MCPServer(server_id="yaml-server", name="yaml", alias="yaml", transport=MCPTransport.http)
    manager.config_mcp_servers = {server.server_id: server}
    row: Final = LiteLLM_MCPServerTable(
        server_id=server.server_id, alias="submission", transport=MCPTransport.http, approval_status=approval_status
    )
    prisma: Final = MagicMock()
    prisma.writer_db = prisma.db
    prisma.db.tx.return_value = nullcontext(prisma.db)
    prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=row)
    prisma.db.litellm_mcpservertable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_mcpservertable.update = AsyncMock(return_value=row)
    overrides: Final = SimpleNamespace(param_value={}, reload_revision=0)
    prisma.db.litellm_config.find_unique = AsyncMock(return_value=overrides)

    async def execute_raw(_query: str, *values: object) -> int:
        if values == ("mcp_catalog", server.server_id, True):
            overrides.param_value = {server.server_id: True}
            overrides.reload_revision += 1
        return 1

    prisma.db.execute_raw = execute_raw
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"supported_db_objects": ["mcp"]})
    monkeypatch.setattr(mgmt_endpoints, "global_mcp_server_manager", manager)

    result: Final = await mgmt_endpoints.set_mcp_server_disabled_state(
        server_id=server.server_id,
        payload=mgmt_endpoints.MCPServerDisabledRequest(disabled=True),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
    )

    assert overrides.param_value == {server.server_id: True}
    assert result.alias == server.alias
    active: Final = manager.get_mcp_server_by_id(server.server_id)
    assert active is not None and active.disabled
    prisma.db.litellm_mcpservertable.update.assert_not_awaited()


def test_does_mcp_server_exist() -> None:
    created_at: Final = datetime(2025, 1, 1)
    records: Final = (
        LiteLLM_MCPServerTable(
            server_id="server-1",
            alias="first",
            url="https://first.example.com/mcp",
            transport=MCPTransport.sse,
            created_at=created_at,
            updated_at=created_at,
        ),
        LiteLLM_MCPServerTable(
            server_id="server-2",
            alias="second",
            url="https://second.example.com/mcp",
            transport=MCPTransport.http,
            created_at=created_at,
            updated_at=created_at,
        ),
    )

    assert does_mcp_server_exist(records, "server-1")
    assert does_mcp_server_exist(records, "server-2")
    assert not does_mcp_server_exist(records, "missing-server")


def test_create_duplicate_mcp_server_returns_conflict_error() -> None:
    conflict: Final = McpIdentifierConflict(
        field="alias",
        value="duplicate-server",
        server_id="existing-server",
    )

    with pytest.raises(HTTPException) as error:
        raise_mcp_write_failure(conflict)

    assert error.value.status_code == 400
    assert error.value.detail == {
        "error": "An MCP server with alias 'duplicate-server' already exists "
        "(server_id=existing-server). MCP server names and aliases must be unique, case-insensitive."
    }


def test_create_mcp_server_direct_normalizes_alias() -> None:
    payload: Final = NewMCPServerRequest(
        server_id="server-1",
        alias="Test Server",
        url="https://server.example.com/mcp",
        transport=MCPTransport.sse,
    )

    validate_and_normalize_mcp_server_payload(payload)

    assert payload.alias == "Test_Server"
    assert payload.url == "https://server.example.com/mcp"
    assert payload.transport == MCPTransport.sse


def test_edit_mcp_server_redacts_credentials() -> None:
    created_at: Final = datetime(2025, 1, 1)
    server: Final = LiteLLM_MCPServerTable(
        server_id="server-1",
        alias="server",
        url="https://server.example.com/mcp",
        transport=MCPTransport.http,
        created_at=created_at,
        updated_at=created_at,
        credentials={"auth_value": "secret-value"},
    )

    redacted: Final = _redact_mcp_credentials(server)

    assert redacted.credentials is None
    assert server.credentials == {"auth_value": "secret-value"}


def test_create_mcp_server_invalid_alias() -> None:
    payload: Final = NewMCPServerRequest(
        alias="invalid-alias",
        url="https://server.example.com/mcp",
        transport=MCPTransport.sse,
    )

    with pytest.raises(HTTPException) as error:
        validate_and_normalize_mcp_server_payload(payload)

    assert error.value.status_code == 400
    assert error.value.detail == {
        "error": "Server name cannot contain '-'. Use an alternative character instead Found: invalid-alias"
    }


def test_validate_mcp_server_name_direct() -> None:
    validate_mcp_server_name("valid_name")
    validate_mcp_server_name("valid name")

    with pytest.raises(Exception, match="Server name cannot contain"):
        validate_mcp_server_name("invalid-name")

    with pytest.raises(HTTPException) as error:
        validate_mcp_server_name("invalid-name", raise_http_exception=True)

    assert error.value.status_code == 400
    assert error.value.detail == {
        "error": "Server name cannot contain '-'. Use an alternative character instead Found: invalid-name"
    }
