from typing import Final

import pytest
from fastapi import HTTPException
from pydantic import SecretStr, ValidationError

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.mcp_server.gateway_dcr_flow import HOSTED_CLIENT_ROUTES
from litellm.proxy.mcp_server.hosted_connectors import (
    HostedConnectorSetup,
    HostedConnectorTeam,
    SetupFailure,
    action_for,
    audience,
    connector,
    hosted_user,
    require,
    server_request,
)
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _session(role: LitellmUserRoles, team: str | None = "a") -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        user_id="operator",
        user_role=role,
        is_session_token=True,
        team_id=team,
        allowed_routes=list(HOSTED_CLIENT_ROUTES),
        metadata={"dpop_jkt": "thumbprint"},
    )


def test_only_interactive_bound_sessions_can_use_the_hosted_flow():
    caller: Final = _session(LitellmUserRoles.PROXY_ADMIN)
    assert hosted_user(caller) == "operator"
    for missing in ({"metadata": {}}, {"allowed_routes": ["llm_api_routes"]}, {"is_session_token": False}):
        with pytest.raises(HTTPException, match="Sign in"):
            require(hosted_user(caller.model_copy(update=missing)))


def test_member_can_submit_a_read_only_request_but_cannot_configure_grants():
    caller: Final = _session(LitellmUserRoles.INTERNAL_USER)
    request: Final = HostedConnectorSetup(action="request", provider="pylon")
    server: Final = server_request(request, caller)
    assert (server.auth_type, server.oauth2_flow, server.credentials) == ("oauth2", "authorization_code", None)
    assert server.alias == server_request(request, caller).alias
    assert server.alias != server_request(request, caller.model_copy(update={"user_id": "another"})).alias
    assert "search_issues" in (server.allowed_tools or ())
    assert "send_issue_note" not in (server.allowed_tools or ())
    for changes in (
        {"action": "configure"},
        {"read_only": False},
        {"audience": "organization"},
        {"token": SecretStr("test")},
    ):
        with pytest.raises(HTTPException) as error:
            require(server_request(request.model_copy(update=changes), caller))
        assert error.value.status_code == 403
    assert action_for(_session(LitellmUserRoles.INTERNAL_USER, None)) == "none"
    assert action_for(_session(LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)) == "none"


def test_shared_account_uses_fixed_service_endpoint_and_explicit_team_grants():
    caller: Final = _session(LitellmUserRoles.PROXY_ADMIN)
    teams: Final = (
        HostedConnectorTeam(id="a", name="A", in_organization=True),
        HostedConnectorTeam(id="b", name="B", in_organization=False),
    )
    setup: Final = HostedConnectorSetup(
        provider="pylon", region="eu", action="configure", audience="organization", token=SecretStr("test")
    )
    server: Final = require(server_request(setup, caller, require(audience(setup, teams))))
    another: Final = HostedConnectorSetup(
        provider="pylon", region="eu", action="configure", audience="organization", token=SecretStr("test")
    )
    assert server.alias != require(server_request(another, caller, ("a",))).alias
    assert (server.auth_type, server.allow_all_keys, server.credentials) == (
        "bearer_token",
        False,
        {"auth_value": "test"},
    )
    assert (
        server.alias == server_request(setup.model_copy(update={"token": SecretStr("changed")}), caller, ("a",)).alias
    )
    assert server.alias != server_request(setup.model_copy(update={"region": "us"}), caller, ("a",)).alias
    assert server.alias != server_request(setup.model_copy(update={"read_only": False}), caller, ("a",)).alias
    assert server.alias != server_request(setup, caller, ("b",)).alias
    assert server_request(setup, caller, ("a", "b")).alias == server_request(setup, caller, ("b", "a")).alias
    assert audience(setup, teams) == ("a",)
    assert isinstance(audience(setup, ()), SetupFailure)
    assert isinstance(
        audience(setup.model_copy(update={"audience": "teams", "teams": ("outside",)}), teams), SetupFailure
    )
    with pytest.raises(ValidationError):
        HostedConnectorSetup.model_validate({**setup.model_dump(), "url": "https://example.com"})
    assert isinstance(server_request(setup.model_copy(update={"token": None}), caller), SetupFailure)
    assert "send_issue_note" in (
        server_request(setup.model_copy(update={"read_only": False}), caller, ("a",)).allowed_tools or ()
    )


def test_catalog_uses_the_callers_grant_and_never_serializes_upstream_credentials():
    server: Final = MCPServer(
        name="tickets",
        server_id="tickets",
        transport="http",
        auth_type="oauth2",
        oauth2_flow="authorization_code",
        authentication_token="test",
    )
    assert connector(server, frozenset({"different"})).state == "connect"
    assert connector(server, frozenset({"tickets"})).model_dump() == {
        "id": "tickets",
        "name": "tickets",
        "state": "connected",
        "description": None,
        "transport": "http",
    }
    assert connector(server.model_copy(update={"auth_type": "oauth_delegate"}), frozenset()).state == "external"
    assert connector(server.model_copy(update={"auth_type": "bearer_token"}), frozenset()).state == "connected"


@pytest.mark.asyncio
async def test_personal_setup_grants_creator_access_and_rechecks_role():
    from unittest.mock import AsyncMock, patch

    from litellm.proxy._types import LiteLLM_MCPServerTable, LiteLLM_UserTable
    from litellm.proxy.management_endpoints import mcp_management_endpoints as endpoints
    from litellm.proxy.mcp_server import bridge_token_flow, hosted_connectors

    caller: Final = _session(LitellmUserRoles.PROXY_ADMIN)
    owner: Final = LiteLLM_UserTable(user_id=caller.user_id, user_role=caller.user_role, teams=["a"])
    setup: Final = HostedConnectorSetup(provider="pylon", action="configure")
    saved: Final = LiteLLM_MCPServerTable(server_id="tickets", transport="http")
    with (
        patch.object(bridge_token_flow, "load_active_user_by_id", return_value=owner) as lookup,
        patch.object(endpoints, "get_prisma_client_or_throw"),
        patch.object(hosted_connectors, "available_teams", return_value=()),
        patch.object(endpoints, "create_mcp_server_if_identifier_free", return_value=saved) as create,
        patch.object(endpoints, "global_mcp_server_manager", AsyncMock()) as registry,
    ):
        receipt: Final = await endpoints.setup_hosted_connector(setup, caller)
        assert receipt.id == "tickets"
        assert create.call_args.args[1].submitted_by == caller.user_id
        assert create.call_args.args[1].submitted_at is None
        registry.invalidate_byom_submitted_servers_cache.assert_awaited_once_with(caller.user_id)
        lookup.return_value = owner.model_copy(update={"user_role": "internal_user"})
        with pytest.raises(HTTPException, match="role changed"):
            await endpoints.setup_hosted_connector(setup, caller)
        create.assert_awaited_once()
