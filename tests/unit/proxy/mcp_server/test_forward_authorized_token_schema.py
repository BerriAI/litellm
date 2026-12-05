"""Unit tests for internal forward_authorized_token model defaults and DB hydration."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast

import pytest

from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer

if TYPE_CHECKING:
    from litellm.proxy._types import LiteLLM_MCPServerTable


def _make_db_row(
    *,
    forward_authorized_token: bool,
    accepted_audiences: list[str],
    required_scopes: list[str],
    scopes_jwt_field: str,
) -> LiteLLM_MCPServerTable:
    row: Final = SimpleNamespace(
        server_id="srv-db-1",
        server_name="billing",
        alias="billing",
        description="Billing MCP",
        transport="http",
        spec_version="2025-03-26",
        auth_type="oauth_delegate",
        url="https://billing.internal/mcp",
        issuer=None,
        authorization_url=None,
        token_url=None,
        registration_url=None,
        oauth2_flow=None,
        token_exchange_endpoint=None,
        audience=None,
        resource=None,
        mcp_info=None,
        static_headers=None,
        extra_headers=None,
        credentials=None,
        command=None,
        args=[],
        env=None,
        mcp_access_groups=None,
        allowed_tools=None,
        disallowed_tools=None,
        allow_all_keys=False,
        available_on_public_internet=False,
        delegate_auth_to_upstream=False,
        oauth_passthrough=False,
        dcr_bridge=None,
        forward_authorized_token=forward_authorized_token,
        accepted_audiences=accepted_audiences,
        required_scopes=required_scopes,
        scopes_jwt_field=scopes_jwt_field,
        per_server_oauth_discovery=False,
        created_at=None,
        updated_at=None,
        tool_name_to_display_name=None,
        tool_name_to_description=None,
        pinned_tools=None,
        is_byok=False,
        byok_description=[],
        byok_api_key_help_url=None,
        source_url=None,
        instructions=None,
        subject_token_type=None,
        token_exchange_profile=None,
        rpm=None,
        mcp_server_cost_info=None,
    )
    return cast("LiteLLM_MCPServerTable", row)


def test_mcp_server_internal_defaults_preserve_existing_behavior() -> None:
    server: Final = MCPServer(
        server_id="srv-1",
        name="billing",
        url="https://billing.internal/mcp",
        transport=MCPTransport.http,
        spec_version="2025-03-26",
        auth_type=MCPAuth.oauth_delegate,
    )
    assert server.forward_authorized_token is False
    assert server.accepted_audiences is None
    assert server.required_scopes is None
    assert server.scopes_jwt_field == "scp"


@pytest.mark.asyncio
async def test_add_mcp_server_from_db_reads_forward_authorized_token_columns() -> None:
    manager: Final = MCPServerManager()
    row: Final = _make_db_row(
        forward_authorized_token=True,
        accepted_audiences=["api://att-billing-mcp"],
        required_scopes=["Mcp.Invoke"],
        scopes_jwt_field="roles",
    )
    server: Final = await manager.build_mcp_server_from_table(
        row,
        credentials_are_encrypted=False,
        register_oauth_discovery=False,
    )
    assert server.forward_authorized_token is True
    assert server.accepted_audiences == ["api://att-billing-mcp"]
    assert server.required_scopes == ["Mcp.Invoke"]
    assert server.scopes_jwt_field == "roles"


@pytest.mark.asyncio
async def test_add_mcp_server_from_db_normalizes_empty_lists_and_blank_scopes_field() -> None:
    manager: Final = MCPServerManager()
    row: Final = _make_db_row(
        forward_authorized_token=False,
        accepted_audiences=[],
        required_scopes=[],
        scopes_jwt_field="   ",
    )
    server: Final = await manager.build_mcp_server_from_table(
        row,
        credentials_are_encrypted=False,
        register_oauth_discovery=False,
    )
    assert server.forward_authorized_token is False
    assert server.accepted_audiences is None
    assert server.required_scopes is None
    assert server.scopes_jwt_field == "scp"
