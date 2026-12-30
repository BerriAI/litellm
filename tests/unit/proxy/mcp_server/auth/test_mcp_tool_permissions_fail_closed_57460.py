"""Regression tests for #57460: get_allowed_tools_for_server fails closed on unexpected errors."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager


def _plain_virtual_key(
    *, tools: list[str] | None = None, toolsets: list[str] | None = None, team_id: str | None = None
) -> UserAPIKeyAuth:
    auth = UserAPIKeyAuth(api_key="<API_KEY>", user_id="user-1", team_id=team_id)
    if tools is not None or toolsets is not None:
        auth.object_permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="op-key-1",
            mcp_servers=["srv-1"],
            mcp_tool_permissions={"srv-1": tools} if tools is not None else None,
            mcp_toolsets=toolsets,
        )
    return auth


@pytest.mark.asyncio
async def test_plain_key_read_only_fails_closed_on_team_lookup_error():
    """A read-only virtual key must deny all tools ([]) rather than allow all (None) on a DB error."""
    auth = _plain_virtual_key(tools=["read_file"], team_id="team-1")
    with patch.object(
        MCPRequestHandler,
        "_get_team_object_permission",
        AsyncMock(side_effect=RuntimeError("transient prisma pool error")),
    ):
        allowed = await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth)
        assert allowed == []
        assert await MCPRequestHandler.is_tool_allowed_for_server("write_file", "srv-1", auth) is False
        assert await MCPRequestHandler.is_tool_allowed_for_server("read_file", "srv-1", auth) is False


@pytest.mark.asyncio
async def test_plain_key_read_only_fails_closed_on_toolset_resolution_error():
    """Unexpected failure resolving key toolsets must return [] instead of None."""
    auth = _plain_virtual_key(tools=["read_file"], toolsets=["ts-read"])
    with (
        patch.object(MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=None)),
        patch.object(
            global_mcp_server_manager,
            "resolve_toolset_tool_permissions",
            AsyncMock(side_effect=RuntimeError("cache deserialization error")),
        ),
    ):
        allowed = await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth)
        assert allowed == []


@pytest.mark.asyncio
async def test_plain_key_read_only_fails_closed_on_expand_tool_permissions_error():
    """Unexpected failure normalizing mcp_tool_permissions must fail closed with []."""
    auth = _plain_virtual_key(tools=["read_file"])
    with (
        patch.object(MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=None)),
        patch.object(
            global_mcp_server_manager,
            "expand_tool_permissions",
            MagicMock(side_effect=RuntimeError("malformed tool map")),
        ),
    ):
        allowed = await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth)
        assert allowed == []


@pytest.mark.asyncio
async def test_plain_key_without_direct_restrictions_fails_closed_on_unexpected_error():
    """Even a key without direct mcp_tool_permissions must fail closed ([]) if lookup raises."""
    auth = _plain_virtual_key(team_id="team-1")
    with patch.object(
        MCPRequestHandler,
        "_get_team_object_permission",
        AsyncMock(side_effect=RuntimeError("db timeout")),
    ):
        allowed = await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth)
        assert allowed == []
        assert await MCPRequestHandler.is_tool_allowed_for_server("delete_all", "srv-1", auth) is False


@pytest.mark.asyncio
async def test_unrestricted_plain_key_still_returns_none_when_resolution_succeeds():
    """Successful unrestricted resolution must still return None (allow all)."""
    auth = _plain_virtual_key()
    with (
        patch.object(MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=None)),
        patch.object(MCPRequestHandler, "_team_access_group_tools_for_server", AsyncMock(return_value=None)),
        patch.object(MCPRequestHandler, "_apply_end_user_tool_ceiling", AsyncMock(return_value=None)),
        patch.object(MCPRequestHandler, "_apply_user_tool_ceiling", AsyncMock(return_value=None)),
        patch.object(MCPRequestHandler, "apply_agent_caller_tool_ceiling", AsyncMock(return_value=None)),
    ):
        allowed = await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth)
        assert allowed is None
        assert await MCPRequestHandler.is_tool_allowed_for_server("any_tool", "srv-1", auth) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("custom", "common_checks", "keyless", "expected"),
    [
        (True, False, False, ["read_file"]),
        (False, False, False, []),
        (True, True, False, []),
        (True, False, True, []),
    ],
)
async def test_absent_team_preserves_only_custom_auth_grants(
    custom: bool, common_checks: bool, keyless: bool, expected: list[str]
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_checks import TeamNotFoundError

    auth = _plain_virtual_key(tools=["read_file"], team_id="external")
    auth.authenticated_by_custom_auth = custom
    with (
        patch.object(proxy_server, "general_settings", {"custom_auth_run_common_checks": common_checks}),
        patch.object(proxy_server, "prisma_client", MagicMock()),
        patch.object(MCPRequestHandler, "_read_permission_team", side_effect=TeamNotFoundError("external")) as read,
    ):
        assert await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth, keyless_source=keyless) == expected
        read.assert_awaited_once()
        assert auth.team_id == "external"


@pytest.mark.asyncio
async def test_custom_auth_catalog_refresh_preserves_external_team_grants() -> None:
    from litellm.proxy.auth.auth_checks import TeamNotFoundError

    auth = _plain_virtual_key(tools=["read_file"], team_id="external")
    auth.authenticated_by_custom_auth = True
    auth.requires_fresh_policy = True
    with patch.object(MCPRequestHandler, "permission_team", side_effect=TeamNotFoundError("external")):
        assert await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth) == ["read_file"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [404, 503])
async def test_custom_auth_unresolved_team_still_denies(status_code: int) -> None:
    from fastapi import HTTPException

    auth = _plain_virtual_key(tools=["read_file"], team_id="external")
    auth.authenticated_by_custom_auth = True
    with patch.object(MCPRequestHandler, "permission_team", side_effect=HTTPException(status_code)):
        assert await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth) == []


@pytest.mark.asyncio
async def test_custom_auth_missing_team_never_drops_known_policy() -> None:
    from litellm.proxy.auth.auth_checks import TeamNotFoundError

    auth = _plain_virtual_key(tools=["read_file"], team_id="external")
    auth.authenticated_by_custom_auth = True
    auth.team_object_permission_id = "team-policy"
    with patch.object(MCPRequestHandler, "permission_team", side_effect=TeamNotFoundError("external")):
        assert await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth) == []


@pytest.mark.asyncio
async def test_custom_auth_missing_team_still_intersects_user_tools() -> None:
    from litellm.proxy.auth.auth_checks import TeamNotFoundError

    auth = _plain_virtual_key(tools=["read_file", "list_files"], team_id="external")
    auth.authenticated_by_custom_auth = True
    user = LiteLLM_ObjectPermissionTable(
        object_permission_id="user-policy", mcp_tool_permissions={"srv-1": ["list_files"]}
    )
    with (
        patch.object(MCPRequestHandler, "permission_team", side_effect=TeamNotFoundError("external")),
        patch.object(MCPRequestHandler, "_get_user_object_permission", return_value=user),
    ):
        assert await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth) == ["list_files"]
