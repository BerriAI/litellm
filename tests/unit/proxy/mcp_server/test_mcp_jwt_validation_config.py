from __future__ import annotations

from typing import Final

import pytest
from pydantic import ValidationError

from litellm.proxy._types import LiteLLM_MCPServerTable, NewMCPServerRequest, UpdateMCPServerRequest
from litellm.proxy.mcp_server.db import (
    _prepare_mcp_server_data,  # pyright: ignore[reportPrivateUsage]  # unit test verifies DB payload normalization directly
)
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerConfig, MCPServerManager
from litellm.types.mcp import MCPAuth, MCPTransport


def test_new_and_update_mcp_server_request_validate_jwt_fields() -> None:
    created: Final = NewMCPServerRequest(
        server_name="att_billing",
        url="https://mcp.example.com/billing",
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
        accepted_audiences=[" api://att-billing ", "https://mcp.example.com"],
        required_scopes=[" Mcp.Invoke ", "Billing.Read"],
        scopes_jwt_field=" roles ",
    )
    assert created.accepted_audiences == ["api://att-billing", "https://mcp.example.com"]
    assert created.required_scopes == ["Mcp.Invoke", "Billing.Read"]
    assert created.scopes_jwt_field == "roles"

    blank_claim: Final = UpdateMCPServerRequest(
        server_id="srv-1",
        scopes_jwt_field="   ",
    )
    assert blank_claim.scopes_jwt_field == "scp"

    with pytest.raises(ValidationError):
        NewMCPServerRequest(
            server_name="bad_aud",
            url="https://mcp.example.com/billing",
            transport=MCPTransport.http,
            auth_type=MCPAuth.true_passthrough,
            accepted_audiences=["   "],
        )

    with pytest.raises(ValidationError):
        UpdateMCPServerRequest(
            server_id="srv-1",
            required_scopes=[""],
        )


def test_prepare_mcp_server_data_create_partial_update_and_clear() -> None:
    create_req: Final = NewMCPServerRequest(
        server_name="att_billing",
        url="https://mcp.example.com/billing",
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
        accepted_audiences=["api://att-billing"],
        required_scopes=["Mcp.Invoke"],
        scopes_jwt_field="roles",
    )
    create_payload: Final = _prepare_mcp_server_data(create_req, exclude_unset=False)
    assert create_payload["accepted_audiences"] == ["api://att-billing"]
    assert create_payload["required_scopes"] == ["Mcp.Invoke"]
    assert create_payload["scopes_jwt_field"] == "roles"

    untouched_update: Final = UpdateMCPServerRequest(
        server_id="srv-1",
        description="renamed",
    )
    untouched_payload: Final = _prepare_mcp_server_data(untouched_update, exclude_unset=True)
    assert "accepted_audiences" not in untouched_payload
    assert "required_scopes" not in untouched_payload
    assert "scopes_jwt_field" not in untouched_payload

    clear_update: Final = UpdateMCPServerRequest(
        server_id="srv-1",
        accepted_audiences=None,
        required_scopes=None,
        scopes_jwt_field="",
    )
    clear_payload: Final = _prepare_mcp_server_data(clear_update, exclude_unset=True)
    assert clear_payload["accepted_audiences"] == []
    assert clear_payload["required_scopes"] == []
    assert clear_payload["scopes_jwt_field"] == "scp"


@pytest.mark.asyncio
async def test_load_servers_from_config_parses_and_validates_jwt_fields() -> None:
    manager: Final = MCPServerManager()
    valid_cfg: Final[dict[str, MCPServerConfig]] = {
        "att_billing": {
            "url": "https://mcp.example.com/billing",
            "transport": MCPTransport.http,
            "auth_type": MCPAuth.true_passthrough,
            "accepted_audiences": [" api://att-billing "],
            "required_scopes": [" Mcp.Invoke "],
            "scopes_jwt_field": " roles ",
        }
    }
    await manager.load_servers_from_config(valid_cfg)
    loaded_servers: Final = manager.get_registry()
    assert len(loaded_servers) == 1
    server: Final = next(iter(loaded_servers.values()))
    assert server.accepted_audiences == ["api://att-billing"]
    assert server.required_scopes == ["Mcp.Invoke"]
    assert server.scopes_jwt_field == "roles"

    bad_manager: Final = MCPServerManager()
    bad_aud_cfg: Final[dict[str, MCPServerConfig]] = {
        "bad_aud": {
            "url": "https://mcp.example.com/billing",
            "transport": MCPTransport.http,
            "auth_type": MCPAuth.true_passthrough,
            "accepted_audiences": "not-a-list",
        }
    }
    with pytest.raises(ValueError, match="accepted_audiences"):
        await bad_manager.load_servers_from_config(bad_aud_cfg)

    bad_scope_cfg: Final[dict[str, MCPServerConfig]] = {
        "bad_scope": {
            "url": "https://mcp.example.com/billing",
            "transport": MCPTransport.http,
            "auth_type": MCPAuth.true_passthrough,
            "required_scopes": ["   "],
        }
    }
    with pytest.raises(ValueError, match="required_scopes"):
        await bad_manager.load_servers_from_config(bad_scope_cfg)

    bad_claim_cfg: Final[dict[str, MCPServerConfig]] = {
        "bad_claim": {
            "url": "https://mcp.example.com/billing",
            "transport": MCPTransport.http,
            "auth_type": MCPAuth.true_passthrough,
            "scopes_jwt_field": "   ",
        }
    }
    with pytest.raises(ValueError, match="scopes_jwt_field"):
        await bad_manager.load_servers_from_config(bad_claim_cfg)


@pytest.mark.asyncio
async def test_db_server_hydration_and_serialization_roundtrip_jwt_fields() -> None:
    manager: Final = MCPServerManager()
    db_row: Final = LiteLLM_MCPServerTable(
        server_id="srv-jwt-1",
        server_name="att_billing",
        alias="att_billing",
        url="https://mcp.example.com/billing",
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
        accepted_audiences=["api://att-billing"],
        required_scopes=["Mcp.Invoke", "Billing.Read"],
        scopes_jwt_field="roles",
    )
    server: Final = await manager.build_mcp_server_from_table(db_row)
    assert server.accepted_audiences == ["api://att-billing"]
    assert server.required_scopes == ["Mcp.Invoke", "Billing.Read"]
    assert server.scopes_jwt_field == "roles"
