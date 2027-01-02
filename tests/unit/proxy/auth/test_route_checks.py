import os
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from typing import Final
from unittest.mock import MagicMock, patch
from urllib.parse import urlencode

import pytest
from fastapi import FastAPI, HTTPException, Request
from starlette.routing import compile_path

from litellm.llms.base_llm.managed_resources.utils import encode_unified_id
from litellm.proxy._types import (
    LiteLLM_JWTAuth,
    LiteLLM_OrganizationMembershipTable,
    LiteLLM_UserTable,
    LiteLLMRoutes,
    LitellmUserRoles,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import _is_api_route_allowed
from litellm.proxy.auth.auth_checks_organization import user_is_org_admin
from litellm.proxy.auth.login_utils import PASSWORD_RESET_ALLOWED_ROUTES
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import router as llm_passthrough_router
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    InitPassThroughEndpointHelpers,
    _register_pass_through_endpoint,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER

DAILY_ACTIVITY_ROUTE_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("/user/daily/activity", "/user/daily/activity/aggregated"),
    ("/user/daily/activity", "/user/daily/activity/aggregated/keys"),
    ("/user/daily/activity", "/user/daily/activity/aggregated/search"),
    ("/user/daily/activity", "/user/daily/activity/aggregated/model_top_keys"),
    ("/user/daily/activity", "/user/daily/activity/export"),
    ("/user/daily/activity", "/user/daily/activity/aggregated/cache_leakage_keys"),
    ("/team/daily/activity", "/team/daily/activity/aggregated"),
    ("/team/daily/activity", "/team/daily/activity/aggregated/keys"),
    ("/team/daily/activity", "/team/daily/activity/aggregated/search"),
    ("/team/daily/activity", "/team/daily/activity/aggregated/model_top_keys"),
    ("/team/daily/activity", "/team/daily/activity/export"),
    ("/tag/daily/activity", "/tag/daily/activity/aggregated"),
    ("/tag/daily/activity", "/tag/daily/activity/aggregated/keys"),
    ("/tag/daily/activity", "/tag/daily/activity/aggregated/search"),
    ("/tag/daily/activity", "/tag/daily/activity/aggregated/model_top_keys"),
    ("/tag/daily/activity", "/tag/daily/activity/export"),
    ("/organization/daily/activity", "/organization/daily/activity/aggregated"),
    ("/organization/daily/activity", "/organization/daily/activity/aggregated/keys"),
    ("/organization/daily/activity", "/organization/daily/activity/aggregated/search"),
    ("/organization/daily/activity", "/organization/daily/activity/aggregated/model_top_keys"),
    ("/organization/daily/activity", "/organization/daily/activity/export"),
    ("/customer/daily/activity", "/customer/daily/activity/aggregated"),
    ("/customer/daily/activity", "/customer/daily/activity/aggregated/keys"),
    ("/customer/daily/activity", "/customer/daily/activity/aggregated/search"),
    ("/customer/daily/activity", "/customer/daily/activity/aggregated/model_top_keys"),
    ("/customer/daily/activity", "/customer/daily/activity/export"),
    ("/customer/daily/activity", "/end_user/daily/activity/aggregated"),
    ("/customer/daily/activity", "/end_user/daily/activity/aggregated/keys"),
    ("/customer/daily/activity", "/end_user/daily/activity/aggregated/search"),
    ("/customer/daily/activity", "/end_user/daily/activity/aggregated/model_top_keys"),
    ("/customer/daily/activity", "/end_user/daily/activity/export"),
    ("/agent/daily/activity", "/agent/daily/activity/aggregated"),
    ("/agent/daily/activity", "/agent/daily/activity/aggregated/keys"),
    ("/agent/daily/activity", "/agent/daily/activity/aggregated/search"),
    ("/agent/daily/activity", "/agent/daily/activity/aggregated/model_top_keys"),
    ("/agent/daily/activity", "/agent/daily/activity/export"),
)

DAILY_ACTIVITY_ROLES: Final[tuple[LitellmUserRoles, ...]] = (
    LitellmUserRoles.PROXY_ADMIN,
    LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    LitellmUserRoles.INTERNAL_USER,
    LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
    LitellmUserRoles.ORG_ADMIN,
    LitellmUserRoles.TEAM,
    LitellmUserRoles.CUSTOMER,
)


def _daily_activity_route_outcome(route: str, user_role: LitellmUserRoles) -> str:
    if user_role == LitellmUserRoles.PROXY_ADMIN:
        return "allowed"
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=user_role.value,
    )
    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=user_role)
    request = MagicMock(spec=Request)
    request.method = "GET"
    request.query_params = {}
    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=user_role.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    except HTTPException as exc:
        return f"denied:{exc.status_code}"
    except Exception as exc:
        return f"denied:{type(exc).__name__}"
    return "allowed"


@pytest.mark.parametrize(("existing_path", "new_path"), DAILY_ACTIVITY_ROUTE_PAIRS)
@pytest.mark.parametrize("user_role", DAILY_ACTIVITY_ROLES)
def test_daily_activity_routes_preserve_route_access_outcomes(
    existing_path: str, new_path: str, user_role: LitellmUserRoles
) -> None:
    assert _daily_activity_route_outcome(new_path, user_role) == _daily_activity_route_outcome(existing_path, user_role)


def test_non_admin_config_update_route_rejected():
    """Test that non-admin users are rejected when trying to call /config/update"""

    # Create a non-admin user object
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,  # Non-admin role
    )

    # Create a non-admin user API key auth
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,  # Non-admin role
    )

    # Create a mock request
    request = MagicMock(spec=Request)
    request.query_params = {}

    # Test that calling /config/update route raises HTTPException with 403 status
    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update") as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/config/update",
            request=request,
            valid_token=valid_token,
            request_data={},
        )

    # Verify the exception is raised with the correct message
    assert "Only proxy admin can be used to generate, delete, update info for new keys/users/teams" in str(
        exc_info.value
    )
    assert "Route=/config/update" in str(exc_info.value)
    assert "Your role=internal_user" in str(exc_info.value)


@pytest.mark.parametrize(
    "role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
@pytest.mark.parametrize(
    "route",
    ["/compliance/eu-ai-act", "/compliance/gdpr"],
)
def test_compliance_routes_open_to_non_admin_roles(role, route):
    """Compliance routes are stateless validators on caller-supplied log data
    — both non-admin internal_user roles can call them."""
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=role,
    )
    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=role)
    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=role,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


@pytest.mark.parametrize(
    "role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
def test_user_banner_read_open_to_non_admin_roles(role):
    """The dashboard banner renders for every authenticated user, so the read
    route must be reachable by non-admin roles."""
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=role,
    )
    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=role)
    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=role,
        route="/get/user_banner",
        request=request,
        valid_token=valid_token,
        request_data={},
    )


@pytest.mark.parametrize(
    "role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
def test_latest_release_info_read_open_to_non_admin_roles(role):  # test-quality-ok: denials raise
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=role,
    )
    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=role)
    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=role,
        route="/get/latest_release_info",
        request=request,
        valid_token=valid_token,
        request_data={},
    )


@pytest.mark.parametrize(
    "role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
def test_reference_exchange_rates_read_open_to_non_admin_roles(role: str) -> None:  # test-quality-ok: denials raise
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=LiteLLM_UserTable(user_id="test_user", user_email="test@example.com", user_role=role),
        _user_role=role,
        route="/get/reference_exchange_rates",
        request=MagicMock(spec=Request),
        valid_token=UserAPIKeyAuth(user_id="test_user", user_role=role),
        request_data={},
    )


def test_user_banner_update_rejected_for_non_admin():
    """Publishing the banner stays admin-only at the route layer."""
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=LitellmUserRoles.INTERNAL_USER.value)
    request = MagicMock(spec=Request)
    request.query_params = {}

    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update") as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/update/user_banner",
            request=request,
            valid_token=valid_token,
            request_data={},
        )

    assert "Route=/update/user_banner" in str(exc_info.value)


def test_proxy_admin_viewer_config_update_route_rejected():
    """Test that proxy admin viewer users are rejected when trying to call /config/update"""

    # Create a proxy admin viewer user object (read-only admin)
    user_obj = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )

    # Create a proxy admin viewer user API key auth
    valid_token = UserAPIKeyAuth(
        user_id="viewer_user",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )

    # Create a mock request
    request = MagicMock(spec=Request)
    request.query_params = {}

    # Test that calling /config/update route raises HTTPException with 403 status
    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            route="/config/update",
            request=request,
            valid_token=valid_token,
            request_data={},
        )

    # Verify the exception is HTTPException with 403 status
    assert exc_info.value.status_code == 403
    assert "user not allowed to access this route" in str(exc_info.value.detail)
    assert "role= proxy_admin_viewer" in str(exc_info.value.detail)


@pytest.mark.parametrize(
    "blocked_route",
    [
        # team write routes that previously fell through the blocklist
        "/team/block",
        "/team/unblock",
        "/team/permissions_update",
        "/team/permissions_bulk_update",
        # JWT key mapping write routes
        "/jwt/key/mapping/new",
        "/jwt/key/mapping/update",
        "/jwt/key/mapping/delete",
        # key write routes
        "/key/bulk_update",
        # path-parameterized key write routes (suffix match)
        "/key/abc123/regenerate",
        "/key/abc123/reset_spend",
        # baseline coverage of routes that were already blocked
        "/team/new",
        "/team/delete",
        "/key/generate",
        "/key/delete",
        "/model/new",
        "/model/delete",
    ],
)
def test_proxy_admin_viewer_blocked_management_writes(blocked_route):
    """View-only admins must be denied on every management write route — the
    fall-through path previously allowed /team/block, /team/unblock,
    /key/bulk_update, /key/{id}/reset_spend, and the JWT key-mapping routes."""
    with pytest.raises(HTTPException) as exc_info:
        RouteChecks._check_proxy_admin_viewer_access(
            route=blocked_route,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            request_data={},
        )
    assert exc_info.value.status_code == 403
    assert blocked_route in str(exc_info.value.detail)


@pytest.mark.parametrize(
    "allowed_read_route",
    [
        "/team/info",
        "/team/list",
        "/v2/team/list",
        "/team/permissions_list",
        "/team/daily/activity",
        "/user/info",
        "/user/list",
        "/key/info",
        "/key/list",
        "/model/info",
        "/jwt/key/mapping/list",
        "/jwt/key/mapping/info",
    ],
)
def test_proxy_admin_viewer_allowed_management_reads(allowed_read_route):
    """View-only admins must still be allowed to read management routes."""
    # Should not raise
    RouteChecks._check_proxy_admin_viewer_access(
        route=allowed_read_route,
        _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
        request_data={},
    )


@pytest.mark.parametrize(
    "group, route",
    (
        ("openai_routes", "/chat/completions"),
        ("skill_hub_routes", "/skill-hub/skills/release-notes/downloads"),
        ("management_routes", "/skill-hub/skills/release-notes/downloads"),
        ("anthropic_routes", "/claude-code/plugins/release-notes/downloads"),
    ),
)
def test_virtual_key_allowed_routes_with_litellm_routes_member_name_allowed(group: str, route: str) -> None:
    """Test that virtual key is allowed to call routes when allowed_routes contains LiteLLMRoutes member name"""

    # Create a UserAPIKeyAuth with allowed_routes containing a LiteLLMRoutes member name
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=[group],
    )

    # Test that a route from the openai_routes group is allowed
    result = RouteChecks.is_virtual_key_allowed_to_call_route(
        route=route,
        valid_token=valid_token,
    )

    assert result is True


@pytest.mark.parametrize(
    "route,method",
    [
        ("/model/update", "POST"),
        ("/model/123e4567-e89b-12d3-a456-426614174000/update", "PATCH"),
        ("/management/v1/customer_organizations", "POST"),
        ("/management/v1/customer_organizations/org-1/default_budgets/budget-1", "DELETE"),
        ("/management/v1/customer_teams/team-1", "PATCH"),
        ("/management/v1/customer_members/member-1", "GET"),
    ],
)
def test_virtual_key_management_routes_allows_model_update(route: str, method: str) -> None:
    valid_token: Final = UserAPIKeyAuth(user_id="test_user", allowed_routes=["management_routes"])

    result: Final = RouteChecks.is_virtual_key_allowed_to_call_route(
        route=route,
        valid_token=valid_token,
        request=_mock_request(method),
    )

    assert result is True


def test_virtual_key_mcp_routes_allows_v1_mcp_server():
    """Regression test for #20325: allow virtual keys to list MCP servers."""

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["mcp_routes"],
    )

    result = RouteChecks.is_virtual_key_allowed_to_call_route(
        route="/v1/mcp/server",
        valid_token=valid_token,
    )

    assert result is True


def test_auth_enforced_passthrough_check_does_not_apply_to_info_routes():
    """Auth-enforced passthrough gating only applies to OpenAI/LLM route groups."""

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["info_routes"],
    )

    with patch.object(
        RouteChecks,
        "is_auth_enforced_pass_through_route",
        return_value=True,
    ) as mock_is_auth_enforced_pass_through_route:
        result = RouteChecks.is_virtual_key_allowed_to_call_route(
            route="/team/info",
            valid_token=valid_token,
        )

    assert result is True
    mock_is_auth_enforced_pass_through_route.assert_not_called()


@pytest.mark.parametrize(
    "route",
    [
        "/v1/mcp/server/register",
        "/v1/mcp/server/health",
        "/v1/mcp/server/submissions",
        "/v1/mcp/server/abc123",
        "/v1/mcp/server/abc123/approve",
        "/v1/mcp/server/oauth/session",
        "/v1/mcp/server/oauth/abc123/authorize",
    ],
)
def test_virtual_key_mcp_routes_allows_v1_mcp_server_subpaths(route):
    """Regression test: mcp_routes must allow /v1/mcp/server sub-paths (register, health, oauth, etc.)."""

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["mcp_routes"],
    )

    result = RouteChecks.is_virtual_key_allowed_to_call_route(
        route=route,
        valid_token=valid_token,
    )

    assert result is True


@pytest.mark.parametrize(
    "route",
    [
        "/v1/mcp/server",
        "/v1/mcp/server/abc-123",
        "/v1/mcp/server/abc-123/approve",
    ],
)
def test_mcp_management_routes_classified_as_management_not_llm_api(route):
    """MCP server CRUD must be management routes, not llm_api routes, so
    DISABLE_LLM_API_ENDPOINTS on admin nodes does not block the Admin UI.

    Note: virtual keys with allowed_routes=["llm_api_routes"] can still call
    *GET* `/v1/mcp/server` and *GET* `/v1/mcp/server/{server_id}` — that
    carve-out is enforced method-aware inside
    `is_virtual_key_allowed_to_call_route`, not by adding the paths to
    `llm_api_routes`. So `is_llm_api_route()` still returns False here and
    `DISABLE_LLM_API_ENDPOINTS` still does not block these paths.
    """

    assert RouteChecks.is_llm_api_route(route=route) is False
    assert RouteChecks.is_management_route(route=route) is True


def _mock_request(method: str) -> Request:
    request = MagicMock(spec=Request)
    request.method = method
    return request


@pytest.mark.parametrize(
    "route",
    [
        "/v1/mcp/server",
        "/v1/mcp/server/abc-123",
    ],
)
def test_virtual_key_llm_api_routes_allows_get_mcp_server_discovery(route):
    """
    Regression test: virtual keys with allowed_routes=["llm_api_routes"] must
    be able to list/inspect MCP servers via GET /v1/mcp/server[/{server_id}].

    The handlers strip credential-bearing fields via
    `_sanitize_mcp_server_list_for_virtual_key` when the caller is a
    restricted virtual key, so GET is safe to expose. The carve-out is
    method-aware (see below) — non-GET requests to the same paths are
    rejected at this layer, so admin-only writes remain gated.
    """

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["llm_api_routes"],
    )

    result = RouteChecks.is_virtual_key_allowed_to_call_route(
        route=route,
        valid_token=valid_token,
        request=_mock_request("GET"),
    )

    assert result is True


@pytest.mark.parametrize(
    "route",
    [
        "/v1/mcp/server",
        "/v1/mcp/server/abc-123",
    ],
)
@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_virtual_key_llm_api_routes_rejects_non_get_mcp_server_discovery(route, method):
    """Method-aware: the MCP server discovery carve-out is GET-only.

    POST/PUT/PATCH/DELETE on `/v1/mcp/server[/{server_id}]` are admin-only
    management writes and must not be reachable via llm_api_routes.
    """

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["llm_api_routes"],
    )

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.is_virtual_key_allowed_to_call_route(
            route=route,
            valid_token=valid_token,
            request=_mock_request(method),
        )

    assert exc_info.value.status_code == 403


def test_virtual_key_llm_api_routes_allows_model_group_info():
    """Regression test: the UI mints virtual keys with key_type="llm_api", which
    maps to allowed_routes=["llm_api_routes"]. The Playground model picker loads
    its options from GET /model_group/info, so that key must reach the route or
    no model can be selected. The handler already scopes the response to the
    models the key can call.
    """

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["llm_api_routes"],
    )

    assert (
        RouteChecks.is_virtual_key_allowed_to_call_route(
            route="/model_group/info",
            valid_token=valid_token,
            request=_mock_request("GET"),
        )
        is True
    )


@pytest.mark.parametrize(
    "route",
    [
        # Multi-segment admin-only sub-paths must NOT be reachable via
        # llm_api_routes, even on GET.
        "/v1/mcp/server/abc-123/approve",
        "/v1/mcp/server/abc-123/reject",
        "/v1/mcp/server/oauth/session",
        "/v1/mcp/server/abc-123/user-credential",
    ],
)
def test_virtual_key_llm_api_routes_rejects_mcp_multi_segment_admin_subpaths(
    route,
):
    """Multi-segment admin-only MCP sub-paths are not reachable via llm_api_routes.

    The discovery carve-out only matches `/v1/mcp/server` and
    `/v1/mcp/server/{server_id}` (single segment after `/server/`), so any
    path with additional segments is rejected even when the request is GET.
    """

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["llm_api_routes"],
    )

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.is_virtual_key_allowed_to_call_route(
            route=route,
            valid_token=valid_token,
            request=_mock_request("GET"),
        )

    assert exc_info.value.status_code == 403


@pytest.mark.parametrize(
    "route, method",
    [
        ("/mcp", "POST"),
        ("/mcp/", "POST"),
        ("/mcp/my-server", "POST"),  # matches the /mcp/{subpath} pattern
        ("/mcp/tools", "GET"),
        ("/mcp/tools/list", "POST"),
        ("/mcp/tools/call", "POST"),
        ("/mcp-rest/tools/list", "GET"),
        ("/mcp-rest/tools/call", "POST"),
        ("/v1/mcp/tools", "GET"),
    ],
)
def test_virtual_key_llm_api_routes_allows_mcp_inference_endpoints(route, method):
    """Every MCP inference/discovery endpoint must be reachable by virtual keys
    scoped to allowed_routes=["llm_api_routes"], the default the Create Key UI
    applies.

    /v1/mcp/tools is the most recent addition: before it joined this group a key
    could list tools via /mcp/tools/list and /mcp-rest/tools/list but got a 403
    on the equivalent /v1/mcp/tools. Unlike /v1/mcp/server, none of these paths
    have a management write counterpart, so they live directly in
    `mcp_inference_routes` rather than behind a method-aware carve-out.
    """

    assert RouteChecks.is_llm_api_route(route=route) is True

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["llm_api_routes"],
    )

    result = RouteChecks.is_virtual_key_allowed_to_call_route(
        route=route,
        valid_token=valid_token,
        request=_mock_request(method),
    )

    assert result is True


@pytest.mark.parametrize("route", ["/model/info", "/v1/model/info"])
def test_virtual_key_llm_api_routes_allows_model_info(route):
    """AI API virtual keys must be able to read model metadata (pricing, mode,
    max_tokens) for the deployments they can already route to. Both the
    unversioned and /v1 paths are the same handler, so both must be reachable.
    """

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["llm_api_routes"],
    )

    result = RouteChecks.is_virtual_key_allowed_to_call_route(
        route=route,
        valid_token=valid_token,
        request=_mock_request("GET"),
    )

    assert result is True


@pytest.mark.parametrize(
    ("route", "is_llm_route"),
    [
        ("/eu_jev/v1/systemone", True),
        ("/eu_jev/v1/systemone/extra", False),
        ("/eu_jev/v1/systemone2", False),
        ("/eu_jev/custom", False),
    ],
)
def test_only_the_built_in_eu_jev_decision_path_is_an_llm_route(route: str, is_llm_route: bool) -> None:
    assert RouteChecks.is_llm_api_route(route=route) is is_llm_route


@pytest.mark.usefixtures("configured_eu_jev_route")
def test_a_pass_through_configured_at_the_eu_jev_decision_path_is_not_an_llm_route() -> None:
    assert RouteChecks.is_llm_api_route(route="/eu_jev/v1/systemone") is False


@pytest.mark.usefixtures("configured_eu_jev_route_with_trailing_slash")
@pytest.mark.parametrize("route", ["/eu_jev/v1/systemone", "/eu_jev/v1/systemone/"])
def test_a_pass_through_configured_at_the_eu_jev_decision_path_with_a_trailing_slash_is_not_an_llm_route(
    route: str,
) -> None:
    assert RouteChecks.is_llm_api_route(route=route) is False


@pytest.mark.parametrize("allowed_route", ["llm_api_routes", "llm_api_routes_without_mcp"])
def test_an_llm_api_key_can_call_the_built_in_eu_jev_decision_route(allowed_route: str) -> None:
    valid_token: Final = UserAPIKeyAuth(user_id="test_user", allowed_routes=[allowed_route])

    assert RouteChecks.is_virtual_key_allowed_to_call_route(
        route="/eu_jev/v1/systemone", valid_token=valid_token, request=_mock_request("POST")
    )


@pytest.mark.parametrize("route", ["/model/info", "/v1/model/info", "/model_group/info"])
def test_model_info_not_classified_as_llm_api(route):
    """Membership in `llm_api_routes` must not promote /model/info to an
    `is_llm_api_route()`. That predicate gates DISABLE_LLM_API_ENDPOINTS,
    global/virtual-key budget enforcement, enforce_user_param and the JWT
    x-litellm-team-id attachment; model metadata is a free read and must stay
    outside all of them.
    """

    assert RouteChecks.is_llm_api_route(route=route) is False


@pytest.mark.parametrize("route", ["/v2/model/info"])
def test_virtual_key_llm_api_routes_denies_other_model_info_routes(route):
    """The grant covers the model metadata reads an AI API key needs. The
    paginated Admin UI listing stays outside it.
    """

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["llm_api_routes"],
    )

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.is_virtual_key_allowed_to_call_route(
            route=route,
            valid_token=valid_token,
            request=_mock_request("GET"),
        )

    assert exc_info.value.status_code == 403


def test_spend_logs_v2_classified_as_management_not_llm_api():
    """Paginated spend logs are a management/spend read route, not an LLM API."""

    assert RouteChecks.is_llm_api_route(route="/spend/logs/v2") is False
    assert RouteChecks.is_management_route(route="/spend/logs/v2") is True


def test_virtual_key_management_routes_allows_spend_logs_v2():
    """Management virtual keys should be allowed to call the v2 spend logs endpoint."""

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["management_routes"],
    )

    result = RouteChecks.is_virtual_key_allowed_to_call_route(
        route="/spend/logs/v2",
        valid_token=valid_token,
    )

    assert result is True


@pytest.mark.parametrize("route", ["/spend/logs", "/spend/logs/v2"])
def test_route_restricted_virtual_key_still_reaches_its_own_spend_logs(route: str) -> None:
    valid_token: Final = UserAPIKeyAuth(user_id="test_user", allowed_routes=["llm_api_routes"])

    assert RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=valid_token) is True
    assert RouteChecks.key_allowed_routes_grant(route=route, valid_token=valid_token) is False


@pytest.mark.parametrize("route", ["/spend/logs/ui", "/global/spend/logs", "/key/list"])
def test_route_restricted_virtual_key_is_denied_other_spend_and_management_routes(route: str) -> None:
    valid_token: Final = UserAPIKeyAuth(user_id="test_user", allowed_routes=["llm_api_routes"])

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=valid_token)

    assert exc_info.value.status_code == 403
    assert exc_info.value.headers == {"x-litellm-error-code": "key_route_not_allowed"}
    assert "Virtual key is not allowed to call this route" in str(exc_info.value.detail)


@pytest.mark.parametrize(
    "route",
    [
        "/mcp/tools/call",
        "/mcp-rest/tools/call",
        "/mcp/tools/list",
        "/token",
        "/mcp/sse",
        "/mcp/sse/",
        "/mcp/sse/messages",
        "/mcp/sse/messages/",
    ],
)
def test_mcp_inference_routes_classified_as_llm_api(route):
    """MCP tool-call / passthrough routes must remain llm_api routes so they
    continue to be blocked by DISABLE_LLM_API_ENDPOINTS on admin nodes."""

    assert RouteChecks.is_llm_api_route(route=route) is True
    assert RouteChecks.is_management_route(route=route) is False


@pytest.mark.parametrize(
    "route",
    [
        "/realtime/client_secrets",
        "/v1/realtime/client_secrets",
        "/openai/v1/realtime/client_secrets",
        "/realtime/calls",
        "/v1/realtime/calls",
        "/openai/v1/realtime/calls",
        "/realtime/transcription_sessions",
        "/v1/realtime/transcription_sessions",
        "/openai/v1/realtime/transcription_sessions",
    ],
)
def test_realtime_webrtc_http_routes_classified_as_llm_api(route):
    """GA Realtime WebRTC HTTP routes must be classified as LLM API routes so
    non-admin virtual keys can call them instead of hitting the admin-only
    401 branch in non_proxy_admin_allowed_routes_check.

    Regression test for https://github.com/BerriAI/litellm/issues/29923
    """

    assert RouteChecks.is_llm_api_route(route=route) is True
    assert RouteChecks.is_management_route(route=route) is False


@pytest.mark.parametrize(
    "route",
    [
        "/realtime/translations",
        "/v1/realtime/translations",
        "/realtime/translations/client_secrets",
        "/v1/realtime/translations/client_secrets",
        "/realtime/translations/calls",
        "/v1/realtime/translations/calls",
    ],
)
def test_realtime_translation_routes_allowed_for_openai_virtual_keys(route):
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["openai_routes"],
    )

    assert RouteChecks.is_llm_api_route(route=route) is True
    assert RouteChecks.is_management_route(route=route) is False
    assert (
        RouteChecks.is_virtual_key_allowed_to_call_route(
            route=route,
            valid_token=valid_token,
        )
        is True
    )


@pytest.mark.parametrize(
    "route",
    [
        "/openai/v1/realtime/translations",
        "/openai/v1/realtime/translations/client_secrets",
        "/openai/v1/realtime/translations/calls",
    ],
)
def test_openai_prefixed_realtime_translation_routes_denied_for_openai_virtual_keys(route: str) -> None:
    valid_token: Final = UserAPIKeyAuth(user_id="test_user", allowed_routes=["openai_routes"])

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=valid_token)

    assert exc_info.value.status_code == 403
    assert f"Tried to call route: {route}" in str(exc_info.value.detail)


_MANAGED_FINE_TUNING_JOB_ID: Final = encode_unified_id(
    "litellm_proxy;model_id:azure-ft-deployment;generic_response_id:ftjob-1"
)


def _check_fine_tuning_job_retrieve(
    route: str, valid_token: UserAPIKeyAuth, user_role: LitellmUserRoles | None = None
) -> None:
    request: Final = Request({"type": "http", "method": "GET", "path": route, "query_string": b"", "headers": []})
    RouteChecks.should_call_route(route=route, valid_token=valid_token, request=request)
    _is_api_route_allowed(
        route=route,
        request=request,
        request_data={},
        valid_token=valid_token,
        user_obj=None if user_role is None else LiteLLM_UserTable(user_id="ft-user", user_role=user_role.value),
    )


def _fine_tuning_job_retrieve_refusal_status(
    route: str, valid_token: UserAPIKeyAuth, user_role: LitellmUserRoles | None
) -> str:
    try:
        _check_fine_tuning_job_retrieve(route, valid_token, user_role)
    except HTTPException as exc:
        return str(exc.status_code)
    except ProxyException as exc:
        return exc.code
    pytest.fail(f"caller was not refused on {route}")


@pytest.mark.parametrize("prefix", ["", "/v1"])
@pytest.mark.parametrize("allowed_routes", [None, ["openai_routes"], ["llm_api_routes"]])
def test_a_virtual_key_without_a_role_can_retrieve_its_managed_fine_tuning_job(
    prefix: str, allowed_routes: list[str] | None
) -> None:
    route: Final = f"{prefix}/fine_tuning/jobs/{_MANAGED_FINE_TUNING_JOB_ID}"

    try:
        _check_fine_tuning_job_retrieve(
            route,
            UserAPIKeyAuth(token="hashed-virtual-key", models=["gpt-4.1-azure"], allowed_routes=allowed_routes),
        )
    except ProxyException as exc:
        pytest.fail(f"virtual key refused on {route}: {exc.message}")


@pytest.mark.parametrize("prefix", ["", "/v1"])
@pytest.mark.parametrize(
    ("allowed_routes", "user_role", "status_code"),
    [
        (None, None, "401"),
        (None, LitellmUserRoles.INTERNAL_USER, "401"),
        (["openai_routes"], None, "403"),
        (["llm_api_routes"], None, "403"),
        (["llm_api_routes_without_mcp"], None, "403"),
        (["/v1/files"], None, "403"),
    ],
    ids=[
        "no_role",
        "internal_user",
        "openai_routes_group",
        "llm_api_routes_group",
        "llm_api_routes_without_mcp_group",
        "other_route",
    ],
)
def test_a_raw_provider_fine_tuning_job_id_stays_closed_to_keys_the_route_was_closed_to(
    prefix: str, allowed_routes: list[str] | None, user_role: LitellmUserRoles | None, status_code: str
) -> None:
    assert (
        _fine_tuning_job_retrieve_refusal_status(
            f"{prefix}/fine_tuning/jobs/ftjob-abc123",
            UserAPIKeyAuth(token="hashed-virtual-key", allowed_routes=allowed_routes),
            user_role,
        )
        == status_code
    )


@pytest.mark.parametrize("prefix", ["", "/v1"])
@pytest.mark.parametrize(
    ("allowed_route", "user_role"),
    [
        (None, LitellmUserRoles.PROXY_ADMIN),
        (None, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY),
        ("/fine_tuning/jobs", None),
        ("/fine_tuning/*", None),
    ],
    ids=["proxy_admin", "proxy_admin_viewer", "allowed_routes_prefix", "allowed_routes_wildcard"],
)
def test_a_raw_provider_fine_tuning_job_id_stays_open_to_callers_the_route_was_open_to(
    prefix: str, allowed_route: str | None, user_role: LitellmUserRoles | None
) -> None:
    route: Final = f"{prefix}/fine_tuning/jobs/ftjob-abc123"

    try:
        _check_fine_tuning_job_retrieve(
            route,
            UserAPIKeyAuth(
                token="hashed-virtual-key", allowed_routes=None if allowed_route is None else [prefix + allowed_route]
            ),
            user_role,
        )
    except ProxyException as exc:
        pytest.fail(f"caller refused on {route}: {exc.message}")


def test_virtual_key_allowed_routes_with_litellm_routes_member_name_denied():
    """Test that virtual key is denied when route is not in the allowed LiteLLMRoutes group"""

    # Create a UserAPIKeyAuth with allowed_routes containing a LiteLLMRoutes member name
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["info_routes"],  # This is a member name in LiteLLMRoutes enum
    )

    # Test that a route NOT in the info_routes group raises an HTTPException
    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.is_virtual_key_allowed_to_call_route(
            route="/chat/completions",  # This is NOT in LiteLLMRoutes.info_routes.value
            valid_token=valid_token,
        )

    # Verify the exception has correct status and message
    assert exc_info.value.status_code == 403
    assert "Virtual key is not allowed to call this route" in str(exc_info.value.detail)
    assert "Only allowed to call routes: ['info_routes']" in str(exc_info.value.detail)
    assert "Tried to call route: /chat/completions" in str(exc_info.value.detail)


@pytest.mark.parametrize(
    "route",
    [
        "/anthropic/v1/messages",
        "/anthropic/v1/count_tokens",
        "/gemini/v1/models",
        "/gemini/countTokens",
        "/nvidia_nim/nim-page-elements/v1/infer",
    ],
)
def test_virtual_key_llm_api_route_includes_passthrough_prefix(route):
    """
    Virtual key with llm_api_routes should allow passthrough routes like /anthropic/v1/messages

    Relevant issue: https://github.com/BerriAI/litellm/issues/14017
    """

    valid_token = UserAPIKeyAuth(user_id="test_user", allowed_routes=["llm_api_routes"])

    result = RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=valid_token)

    assert result is True


@pytest.mark.parametrize(
    "route",
    [
        "/v1beta/models/gemini-2.5-flash:countTokens",
        "/v1beta/models/gemini-2.0-flash:generateContent",
        "/v1beta/models/bedrock/claude-sonnet-3.7:generateContent",
        "/v1beta/models/gemini-1.5-pro:streamGenerateContent",
        "/v1/models/gemini-2.5-flash:countTokens",
        "/v1/models/gemini-2.0-flash:generateContent",
        "/v1/models/bedrock/claude-sonnet-3.7:generateContent",
        "/v1/models/gemini-1.5-pro:streamGenerateContent",
        "/models/gemini-2.5-flash:countTokens",
        "/models/gemini-2.0-flash:generateContent",
        "/models/bedrock/claude-sonnet-3.7:generateContent",
        "/models/gemini-1.5-pro:streamGenerateContent",
    ],
)
def test_virtual_key_llm_api_routes_allows_google_routes(route):
    """
    Test that virtual keys with llm_api_routes permission can access Google AI Studio routes.
    """

    valid_token = UserAPIKeyAuth(user_id="test_user", allowed_routes=["llm_api_routes"])

    result = RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=valid_token)

    assert result is True


@pytest.mark.parametrize(
    "route",
    [
        "/v1beta/models/google-gemini-2-5-pro-code-reviewer-k8s:generateContent",
        "/v1beta/models/gemini-2.5-flash-exp:countTokens",
        "/v1beta/models/custom-model-name-123:streamGenerateContent",
        "/v1beta/models/bedrock/claude-sonnet-3.7:generateContent",
        "/models/google-gemini-2-5-pro-code-reviewer-k8s:generateContent",
        "/models/gemini-2.5-flash-exp:countTokens",
        "/models/custom-model-name-123:streamGenerateContent",
        "/models/bedrock/claude-sonnet-3.7:generateContent",
    ],
)
def test_google_routes_with_dynamic_model_names_recognized_as_llm_api_route(route):
    """
    Test that Google routes with dynamic model names (including custom names) are recognized as LLM API routes.

    This test verifies the fix for the issue where routes like:
    /v1beta/models/google-gemini-2-5-pro-code-reviewer-k8s:generateContent
    were incorrectly classified as "custom admin only route" instead of LLM API routes.

    The fix adds pattern matching for Google routes with placeholders like {model_name}.
    """

    # Test that the route is recognized as an LLM API route
    assert RouteChecks.is_llm_api_route(route) is True


def test_google_routes_with_dynamic_model_names_accessible_to_internal_users():
    """
    Test that internal users can access Google routes with dynamic model names.

    This ensures that routes like /v1beta/models/{model_name}:generateContent
    are properly accessible to internal users and not blocked as admin-only routes.
    """

    # Create an internal user object
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )

    # Create an internal user API key auth
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )

    # Create a mock request
    request = MagicMock(spec=Request)
    request.query_params = {}

    # Test that calling Google route with dynamic model name does NOT raise an exception
    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/v1beta/models/google-gemini-2-5-pro-code-reviewer-k8s:generateContent",
            request=request,
            valid_token=valid_token,
            request_data={"contents": [{"parts": [{"text": "test"}]}]},
        )
        # If no exception is raised, the test passes
    except Exception as e:
        pytest.fail(f"Internal user should be able to access Google generateContent route. Got error: {e!s}")


def test_virtual_key_allowed_routes_with_multiple_litellm_routes_member_names():
    """Test that virtual key works with multiple LiteLLMRoutes member names in allowed_routes"""

    # Create a UserAPIKeyAuth with multiple LiteLLMRoutes member names
    valid_token = UserAPIKeyAuth(user_id="test_user", allowed_routes=["openai_routes", "info_routes"])

    # Test that routes from both groups are allowed
    result1 = RouteChecks.is_virtual_key_allowed_to_call_route(
        route="/chat/completions",
        valid_token=valid_token,  # This is in openai_routes
    )

    result2 = RouteChecks.is_virtual_key_allowed_to_call_route(
        route="/user/info",
        valid_token=valid_token,  # This is in info_routes
    )

    assert result1 is True
    assert result2 is True


def test_virtual_key_allowed_routes_with_mixed_member_names_and_explicit_routes():
    """Test that virtual key works with both LiteLLMRoutes member names and explicit routes"""

    # Create a UserAPIKeyAuth with both member names and explicit routes
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=[
            "info_routes",
            "/custom/route",
        ],  # Mix of member name and explicit route
    )

    # Test that both info routes and explicit custom route are allowed
    result1 = RouteChecks.is_virtual_key_allowed_to_call_route(
        route="/user/info",
        valid_token=valid_token,  # This is in info_routes
    )

    result2 = RouteChecks.is_virtual_key_allowed_to_call_route(
        route="/custom/route",
        valid_token=valid_token,  # This is explicitly listed
    )

    assert result1 is True
    assert result2 is True


def test_virtual_key_allowed_routes_with_no_member_names_only_explicit():
    """Test that virtual key works when allowed_routes contains only explicit routes (no member names)"""

    # Create a UserAPIKeyAuth with only explicit routes (no LiteLLMRoutes member names)
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["/chat/completions", "/custom/route"],  # Only explicit routes
    )

    # Test that explicit routes are allowed
    result1 = RouteChecks.is_virtual_key_allowed_to_call_route(route="/chat/completions", valid_token=valid_token)

    result2 = RouteChecks.is_virtual_key_allowed_to_call_route(route="/custom/route", valid_token=valid_token)

    assert result1 is True
    assert result2 is True

    # Test that non-allowed route raises HTTPException
    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.is_virtual_key_allowed_to_call_route(
            route="/user/info",
            valid_token=valid_token,  # Not in allowed routes
        )

    assert exc_info.value.status_code == 403
    assert "Virtual key is not allowed to call this route" in str(exc_info.value.detail)


@pytest.mark.parametrize(
    "allowed_route, route",
    [
        ("/v1/models", "/v1/models/gemini-text:generateContent"),
        ("/v1/models/*", "/v1/models/gemini-text:streamGenerateContent"),
        ("/v1/models*", "/v1/models/gemini-text:countTokens"),
        ("/v1/model*", "/v1/models/gemini-text:generateContent"),
        ("/v1/m*", "/v1/models/gemini-text:streamGenerateContent"),
        ("/v1/models/gemini-text*", "/v1/models/gemini-text:generateContent"),
        ("/v1/models*", "/v1/models/gemini-text:generateContent\n"),
        ("/v1/models/*", "/v1/models/:generateContent"),
        ("/v1/models", "/v1/models/:countTokens"),
        ("internal_user_routes", "/v1/models/gemini-text:generateContent"),
        ("internal_user_routes", "/v1/models/:streamGenerateContent"),
    ],
)
def test_virtual_key_openai_models_grant_does_not_reach_gemini_v1_inference(allowed_route: str, route: str) -> None:
    valid_token: Final = UserAPIKeyAuth(user_id="test_user", allowed_routes=[allowed_route])

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=valid_token)

    assert exc_info.value.status_code == 403


@pytest.mark.parametrize(
    "allowed_route, route",
    [
        ("/v1/models", "/v1/models/gemini-text"),
        ("/v1/models/*", "/v1/models/llama3:8b"),
        ("/v1/model*", "/v1/models/gemini-text"),
        ("/v1*", "/v1/models/gemini-text:generateContent"),
        ("/v1/models/gemini-text:generateContent", "/v1/models/gemini-text:generateContent"),
        ("/v1/*", "/v1/models/gemini-text:streamGenerateContent"),
        ("/v1", "/v1/models/gemini-text:countTokens"),
        ("google_routes", "/v1/models/gemini-text:generateContent"),
        ("llm_api_routes", "/v1/models/gemini-text:countTokens"),
        ("internal_user_routes", "/v1/models/llama3:8b"),
        ("google_routes", "/v1/interactions"),
        ("google_routes", "/v1/interactions/abc123"),
        ("llm_api_routes", "/v1/interactions/abc123/cancel"),
    ],
)
def test_virtual_key_grant_that_names_the_route_reaches_gemini_v1_routes(allowed_route: str, route: str) -> None:
    valid_token: Final = UserAPIKeyAuth(user_id="test_user", allowed_routes=[allowed_route])

    assert RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=valid_token) is True


def test_anthropic_count_tokens_route_is_llm_api_route():
    """Test that /v1/messages/count_tokens is recognized as an LLM API route for Anthropic"""

    # Test the core anthropic routes
    assert RouteChecks.is_llm_api_route("/v1/messages") is True
    assert RouteChecks.is_llm_api_route("/v1/messages/count_tokens") is True


def test_anthropic_count_tokens_route_accessible_to_internal_users():
    """Test that internal users can access the Anthropic count_tokens route"""

    # Test that the route is recognized as an LLM API route (which means it's accessible to internal users)
    # This is the core check that was failing in the original issue
    assert RouteChecks.is_llm_api_route("/v1/messages/count_tokens") is True

    # Also test that the regular messages route still works
    assert RouteChecks.is_llm_api_route("/v1/messages") is True


_CLAUDE_CODE_GATEWAY_ROUTES: Final = (
    "/claude_code_gateway/v1/messages",
    "/claude_code_gateway/v1/messages/count_tokens",
    "/claude_code_gateway/managed/settings",
    "/claude_code_gateway/v1/metrics",
    "/claude_code_gateway/v1/logs",
    "/claude_code_gateway/v1/traces",
)


@pytest.mark.parametrize("route", _CLAUDE_CODE_GATEWAY_ROUTES)
@pytest.mark.parametrize("role", [LitellmUserRoles.INTERNAL_USER.value, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value])
def test_claude_code_gateway_routes_open_to_signed_in_cli_users(role: str, route: str):
    user_obj: Final = LiteLLM_UserTable(user_id="test_user", user_email="test@example.com", user_role=role)
    valid_token: Final = UserAPIKeyAuth(user_id="test_user", user_role=role)
    request: Final = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=role,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


def test_virtual_key_llm_api_routes_allows_registered_pass_through_endpoints():
    """
    Virtual keys with llm_api_routes can access auth=true pass-through endpoints only when
    allowed_passthrough_routes is configured on the key or team.
    """

    mock_registered_routes = {
        "test-uuid-1:exact:/azure-assistant:DELETE,GET,PATCH,POST,PUT": {
            "endpoint_id": "test-uuid-1",
            "path": "/azure-assistant",
            "type": "exact",
            "auth": True,
        },
        "test-uuid-2:subpath:/custom-endpoint:DELETE,GET,PATCH,POST,PUT": {
            "endpoint_id": "test-uuid-2",
            "path": "/custom-endpoint",
            "type": "subpath",
            "auth": True,
        },
    }

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            mock_registered_routes,
        ),
        patch(
            "litellm.proxy.utils.get_server_root_path",
            return_value="/",
        ),
    ):
        valid_token = UserAPIKeyAuth(
            user_id="test_user",
            allowed_routes=["llm_api_routes"],
            metadata={
                "allowed_passthrough_routes": [
                    "/azure-assistant",
                    "/custom-endpoint",
                ]
            },
        )

        assert (
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/azure-assistant",
                valid_token=valid_token,
            )
            is True
        )
        assert (
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/custom-endpoint/openai/assistants",
                valid_token=valid_token,
            )
            is True
        )
        assert (
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/custom-endpoint",
                valid_token=valid_token,
            )
            is True
        )


def test_virtual_key_llm_api_routes_allows_non_auth_enforced_pass_through_endpoints():
    """
    Virtual keys with llm_api_routes can access registered pass-through endpoints that
    are NOT auth-enforced (auth=false) without configuring allowed_passthrough_routes.
    This is the original behaviour and must not regress.
    """

    mock_registered_routes = {
        "test-uuid-1:exact:/azure-assistant:DELETE,GET,PATCH,POST,PUT": {
            "endpoint_id": "test-uuid-1",
            "path": "/azure-assistant",
            "type": "exact",
            "auth": False,
        },
        "test-uuid-2:subpath:/custom-endpoint:DELETE,GET,PATCH,POST,PUT": {
            "endpoint_id": "test-uuid-2",
            "path": "/custom-endpoint",
            "type": "subpath",
            "auth": False,
        },
    }

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            mock_registered_routes,
        ),
        patch(
            "litellm.proxy.utils.get_server_root_path",
            return_value="/",
        ),
    ):
        valid_token = UserAPIKeyAuth(
            user_id="test_user",
            allowed_routes=["llm_api_routes"],
        )

        assert (
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/azure-assistant",
                valid_token=valid_token,
            )
            is True
        )
        assert (
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/custom-endpoint/openai/assistants",
                valid_token=valid_token,
            )
            is True
        )
        assert (
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/custom-endpoint",
                valid_token=valid_token,
            )
            is True
        )


def test_virtual_key_llm_api_routes_denies_auth_pass_through_without_allowlist():
    """auth=true pass-through must not be reachable via llm_api_routes alone."""

    mock_registered_routes = {
        "test-uuid-1:exact:/azure-assistant:GET,POST": {
            "endpoint_id": "test-uuid-1",
            "path": "/azure-assistant",
            "type": "exact",
            "auth": True,
        },
    }

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            mock_registered_routes,
        ),
        patch(
            "litellm.proxy.utils.get_server_root_path",
            return_value="/",
        ),
    ):
        valid_token = UserAPIKeyAuth(
            user_id="test_user",
            allowed_routes=["llm_api_routes"],
        )

        with pytest.raises(HTTPException) as exc_info:
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/azure-assistant",
                valid_token=valid_token,
            )
        assert exc_info.value.status_code == 403
        assert "allowed_passthrough_routes" in exc_info.value.detail


def test_virtual_key_llm_api_routes_uses_method_specific_auth_setting():
    """Same-path pass-through routes must be checked against the request method."""

    mock_registered_routes = {
        "test-uuid-1:exact:/custom:GET": {
            "endpoint_id": "test-uuid-1",
            "path": "/custom",
            "type": "exact",
            "methods": ["GET"],
            "auth": False,
        },
        "test-uuid-2:exact:/custom:POST": {
            "endpoint_id": "test-uuid-2",
            "path": "/custom",
            "type": "exact",
            "methods": ["POST"],
            "auth": True,
        },
    }

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            mock_registered_routes,
        ),
        patch(
            "litellm.proxy.utils.get_server_root_path",
            return_value="/",
        ),
    ):
        valid_token = UserAPIKeyAuth(
            user_id="test_user",
            allowed_routes=["llm_api_routes"],
        )

        get_request = MagicMock(spec=Request)
        get_request.method = "GET"
        assert (
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/custom",
                valid_token=valid_token,
                request=get_request,
            )
            is True
        )

        post_request = MagicMock(spec=Request)
        post_request.method = "POST"
        with pytest.raises(HTTPException) as exc_info:
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/custom",
                valid_token=valid_token,
                request=post_request,
            )

        assert exc_info.value.status_code == 403


def test_non_proxy_admin_denies_auth_pass_through_without_allowlist():
    """Internal users must not bypass allowed_passthrough_routes via openai_routes."""

    mock_registered_routes = {
        "test-uuid-1:exact:/my-pass-through:GET,POST": {
            "endpoint_id": "test-uuid-1",
            "path": "/my-pass-through",
            "type": "exact",
            "auth": True,
        },
    }

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            mock_registered_routes,
        ),
        patch(
            "litellm.proxy.utils.get_server_root_path",
            return_value="/",
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            RouteChecks.non_proxy_admin_allowed_routes_check(
                user_obj=None,
                _user_role=LitellmUserRoles.INTERNAL_USER.value,
                route="/my-pass-through",
                request=MagicMock(spec=Request),
                valid_token=valid_token,
                request_data={},
            )
        assert exc_info.value.status_code == 403
        assert "allowed_passthrough_routes" in exc_info.value.detail


@pytest.mark.parametrize(
    "route",
    [
        "/watsonx/ml/v1/text/generation",
        "/watsonx/v2/projects",
        "/langfuse/api/public/traces",
        "/langfuse/api/public/ingestion",
        "/fal_ai/fal-ai/flux/schnell",
        "/fal_ai/fal-ai/flux/requests/some-request-id",
    ],
)
def test_non_proxy_admin_denies_proxy_credential_pass_through_without_allowlist(route):
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route=route,
            request=MagicMock(spec=Request),
            valid_token=valid_token,
            request_data={},
        )

    assert exc_info.value.status_code == 403, exc_info.value.detail
    assert "allowed_passthrough_routes" in exc_info.value.detail


@pytest.mark.parametrize(
    ("route", "allowed_route"),
    [
        ("/watsonx/ml/v1/text/generation", "/watsonx"),
        ("/langfuse/api/public/traces", "/langfuse"),
        ("/fal_ai/fal-ai/flux/schnell", "/fal_ai"),
        ("/fal_ai/fal-ai/flux/schnell", "/fal_ai/fal-ai/flux"),
    ],
)
def test_non_proxy_admin_allows_proxy_credential_pass_through_with_key_allowlist(route, allowed_route):
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": [allowed_route]},
    )

    assert (
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route=route,
            request=MagicMock(spec=Request),
            valid_token=valid_token,
            request_data={},
        )
        is None
    )


@pytest.mark.parametrize(
    ("route", "metadata"),
    [
        ("/fal_ai/fal-ai/flux/schnell", {"allowed_passthrough_routes": ["/openai"]}),
        ("/fal_ai/fal-ai/flux/schnell", {"allowed_passthrough_routes": ["/fal_ai/fal-ai/kling-video"]}),
        (
            "/fal_ai/fal-ai/flux/schnell",
            {"allowed_passthrough_routes": ["/fal_ai"], "denied_passthrough_routes": ["/fal_ai/fal-ai/flux"]},
        ),
    ],
)
def test_key_route_lists_that_leave_out_a_fal_ai_route_deny_it(route, metadata):
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata=metadata,
    )

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route=route,
            request=MagicMock(spec=Request),
            valid_token=valid_token,
            request_data={},
        )

    assert exc_info.value.status_code == 403, exc_info.value.detail


@pytest.mark.parametrize(
    "route", ["/watsonxyz/models", "/fal_aix/models", "/anthropic/v1/messages", "/openai/v1/chat/completions"]
)
def test_other_mapped_pass_through_routes_stay_open_to_non_proxy_admin(route):
    assert RouteChecks.is_auth_enforced_pass_through_route(route=route, method="POST") is False


def test_non_proxy_admin_allows_auth_pass_through_with_team_allowlist():
    mock_registered_routes = {
        "test-uuid-1:exact:/my-pass-through:GET,POST": {
            "endpoint_id": "test-uuid-1",
            "path": "/my-pass-through",
            "type": "exact",
            "auth": True,
        },
    }

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        team_metadata={"allowed_passthrough_routes": ["/my-pass-through"]},
    )

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            mock_registered_routes,
        ),
        patch(
            "litellm.proxy.utils.get_server_root_path",
            return_value="/",
        ),
    ):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/my-pass-through",
            request=MagicMock(spec=Request),
            valid_token=valid_token,
            request_data={},
        )


@pytest.mark.parametrize(
    "route, team_allowed_routes, expected",
    [
        ("/model-host/v1/extractor/predict", ["/model-host/*"], True),
        ("/model-host", ["/model-host/*"], False),
        ("/model-host/v1/extractor", ["/model-host/v1/extractor"], True),
        ("/model-host/v1/extractor/predict", ["/model-host/v1/extractor"], False),
        ("/other/v1/extractor", ["/model-host/*"], False),
        ("/model-host/v1/extractor", ["openai_routes", "llm_api_routes", "mapped_pass_through_routes"], False),
        ("/model-host/v1/extractor", ["*"], False),
        ("/model-host/v1/extractor", ["/*"], False),
        ("/model-host/v1/extractor", [], False),
    ],
)
def test_jwt_team_routes_grant_pass_through_only_for_explicit_paths(route, team_allowed_routes, expected):
    assert (
        RouteChecks.jwt_team_routes_grant_pass_through(route=route, team_allowed_routes=team_allowed_routes) is expected
    )


_AUTH_ENFORCED_MODEL_HOST_ROUTES: Final = {
    "test-uuid-1:subpath:/model-host/v1/extractor:GET,POST": {
        "endpoint_id": "test-uuid-1",
        "path": "/model-host/v1/extractor",
        "type": "subpath",
        "auth": True,
    },
}


def _check_model_host_route_as(valid_token: UserAPIKeyAuth, team_allowed_routes: list[str]) -> None:
    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            _AUTH_ENFORCED_MODEL_HOST_ROUTES,
        ),
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch(
            "litellm.proxy.proxy_server.litellm_jwtauth",
            LiteLLM_JWTAuth(team_allowed_routes=team_allowed_routes),
        ),
    ):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/model-host/v1/extractor/predict",
            request=MagicMock(spec=Request),
            valid_token=valid_token,
            request_data={},
        )


def test_non_proxy_admin_allows_auth_pass_through_for_jwt_team_allowed_routes_wildcard():
    jwt_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        team_id="team-a",
        jwt_claims={"sub": "test_user"},
    )

    _check_model_host_route_as(jwt_token, team_allowed_routes=["openai_routes", "/model-host/*"])


def test_non_proxy_admin_denies_auth_pass_through_for_jwt_when_only_route_groups_configured():
    jwt_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        team_id="team-a",
        jwt_claims={"sub": "test_user"},
    )

    with pytest.raises(HTTPException) as exc_info:
        _check_model_host_route_as(jwt_token, team_allowed_routes=["openai_routes", "mapped_pass_through_routes"])

    assert exc_info.value.status_code == 403, exc_info.value.detail
    assert "allowed_passthrough_routes" in exc_info.value.detail


@pytest.mark.parametrize(
    "api_key, team_id, jwt_claims",
    [
        ("sk-test-key", "team-a", None),
        ("sk-test-key", "team-a", {"sub": "test_user"}),
        (None, "team-a", None),
        (None, None, {"sub": "test_user"}),
    ],
    ids=["plain_virtual_key", "jwt_mapped_virtual_key", "keyless_non_jwt_caller", "jwt_without_team"],
)
def test_non_proxy_admin_jwt_team_allowed_routes_grant_pass_through_only_to_jwt_team_callers(
    api_key, team_id, jwt_claims
):
    caller: Final = UserAPIKeyAuth(
        api_key=api_key,
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        team_id=team_id,
        jwt_claims=jwt_claims,
    )

    with pytest.raises(HTTPException) as exc_info:
        _check_model_host_route_as(caller, team_allowed_routes=["openai_routes", "/model-host/*"])

    assert exc_info.value.status_code == 403, exc_info.value.detail
    assert "allowed_passthrough_routes" in exc_info.value.detail


def test_virtual_key_without_llm_api_routes_cannot_access_pass_through():
    """
    Test that virtual keys without llm_api_routes permission cannot access registered pass-through endpoints.
    """

    # Mock the registered pass-through routes
    mock_registered_routes = {
        "test-uuid-1:exact:/azure-assistant": {
            "endpoint_id": "test-uuid-1",
            "path": "/azure-assistant",
            "type": "exact",
        },
    }

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            mock_registered_routes,
        ),
        patch(
            "litellm.proxy.utils.get_server_root_path",
            return_value="/",
        ),
    ):
        # Create a virtual key without llm_api_routes permission
        valid_token = UserAPIKeyAuth(
            user_id="test_user",
            allowed_routes=["info_routes"],
        )

        # Test that access is denied
        with pytest.raises(HTTPException) as exc_info:
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/azure-assistant",
                valid_token=valid_token,
            )

        assert exc_info.value.status_code == 403
        assert "Virtual key is not allowed to call this route" in str(exc_info.value.detail)


def test_check_passthrough_route_access_key_metadata_exact_match():
    """Test that key metadata allowed_passthrough_routes allows exact match"""

    # Create a UserAPIKeyAuth with allowed_passthrough_routes in metadata
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={"allowed_passthrough_routes": ["/custom-endpoint"]},
    )

    # Test exact match
    result = RouteChecks.check_passthrough_route_access(
        route="/custom-endpoint",
        user_api_key_dict=valid_token,
    )

    assert result is True


def test_check_passthrough_route_access_key_metadata_prefix_match():
    """Test that key metadata allowed_passthrough_routes allows prefix match"""

    # Create a UserAPIKeyAuth with allowed_passthrough_routes in metadata
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={"allowed_passthrough_routes": ["/custom-endpoint"]},
    )

    # Test prefix match
    result = RouteChecks.check_passthrough_route_access(
        route="/custom-endpoint/v1/chat/completions",
        user_api_key_dict=valid_token,
    )

    assert result is True


def test_check_passthrough_route_access_key_metadata_no_match():
    """Test that key metadata allowed_passthrough_routes denies non-matching routes"""

    # Create a UserAPIKeyAuth with allowed_passthrough_routes in metadata
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={"allowed_passthrough_routes": ["/custom-endpoint"]},
    )

    # Test non-matching route
    result = RouteChecks.check_passthrough_route_access(
        route="/other-endpoint",
        user_api_key_dict=valid_token,
    )

    assert result is False


def test_check_passthrough_route_access_team_metadata_exact_match():
    """Test that team metadata allowed_passthrough_routes allows exact match"""

    # Create a UserAPIKeyAuth with allowed_passthrough_routes in team_metadata
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={},
        team_metadata={"allowed_passthrough_routes": ["/team-endpoint"]},
    )

    # Test exact match
    result = RouteChecks.check_passthrough_route_access(
        route="/team-endpoint",
        user_api_key_dict=valid_token,
    )

    assert result is True


def test_check_passthrough_route_access_team_metadata_prefix_match():
    """Test that team metadata allowed_passthrough_routes allows prefix match"""

    # Create a UserAPIKeyAuth with allowed_passthrough_routes in team_metadata
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={},
        team_metadata={"allowed_passthrough_routes": ["/team-endpoint"]},
    )

    # Test prefix match
    result = RouteChecks.check_passthrough_route_access(
        route="/team-endpoint/v1/messages",
        user_api_key_dict=valid_token,
    )

    assert result is True


def test_check_passthrough_route_access_team_metadata_no_match():
    """Test that team metadata allowed_passthrough_routes denies non-matching routes"""

    # Create a UserAPIKeyAuth with allowed_passthrough_routes in team_metadata
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={},
        team_metadata={"allowed_passthrough_routes": ["/team-endpoint"]},
    )

    # Test non-matching route
    result = RouteChecks.check_passthrough_route_access(
        route="/other-endpoint",
        user_api_key_dict=valid_token,
    )

    assert result is False


def test_check_passthrough_route_access_key_metadata_takes_precedence():
    """Test that key metadata takes precedence over team metadata"""

    # Create a UserAPIKeyAuth with different allowed_passthrough_routes in both metadata
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={"allowed_passthrough_routes": ["/key-endpoint"]},
        team_metadata={"allowed_passthrough_routes": ["/team-endpoint"]},
    )

    # Test that key endpoint is allowed
    result1 = RouteChecks.check_passthrough_route_access(
        route="/key-endpoint",
        user_api_key_dict=valid_token,
    )

    # Test that team endpoint is NOT allowed (key metadata takes precedence)
    result2 = RouteChecks.check_passthrough_route_access(
        route="/team-endpoint",
        user_api_key_dict=valid_token,
    )

    assert result1 is True
    assert result2 is False


def test_check_passthrough_route_access_no_metadata():
    """Test that route is denied when metadata and team_metadata don't have allowed_passthrough_routes"""

    # Create a UserAPIKeyAuth without allowed_passthrough_routes
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
    )

    # Test that route is denied
    result = RouteChecks.check_passthrough_route_access(
        route="/any-endpoint",
        user_api_key_dict=valid_token,
    )

    assert result is False


def test_check_passthrough_route_access_no_allowed_passthrough_routes_key():
    """Test that route is denied when allowed_passthrough_routes is not in metadata"""

    # Create a UserAPIKeyAuth with metadata but no allowed_passthrough_routes
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={"other_field": "value"},
        team_metadata={},
    )

    # Test that route is denied
    result = RouteChecks.check_passthrough_route_access(
        route="/any-endpoint",
        user_api_key_dict=valid_token,
    )

    assert result is False


def test_check_passthrough_route_access_allowed_passthrough_routes_is_none():
    """Test that route is denied when allowed_passthrough_routes is None"""

    # Create a UserAPIKeyAuth with allowed_passthrough_routes set to None
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={"allowed_passthrough_routes": None},
        team_metadata={"allowed_passthrough_routes": None},
    )

    # Test that route is denied
    result = RouteChecks.check_passthrough_route_access(
        route="/any-endpoint",
        user_api_key_dict=valid_token,
    )

    assert result is False


def test_check_passthrough_route_access_multiple_routes():
    """Test that multiple allowed_passthrough_routes work correctly"""

    # Create a UserAPIKeyAuth with multiple allowed_passthrough_routes
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={
            "allowed_passthrough_routes": [
                "/endpoint-1",
                "/endpoint-2",
                "/endpoint-3",
            ]
        },
    )

    # Test that all allowed routes work
    result1 = RouteChecks.check_passthrough_route_access(
        route="/endpoint-1/v1/chat",
        user_api_key_dict=valid_token,
    )
    result2 = RouteChecks.check_passthrough_route_access(
        route="/endpoint-2",
        user_api_key_dict=valid_token,
    )
    result3 = RouteChecks.check_passthrough_route_access(
        route="/endpoint-3/completions",
        user_api_key_dict=valid_token,
    )

    # Test that non-allowed route fails
    result4 = RouteChecks.check_passthrough_route_access(
        route="/endpoint-4",
        user_api_key_dict=valid_token,
    )

    assert result1 is True
    assert result2 is True
    assert result3 is True
    assert result4 is False


def test_check_passthrough_route_access_prevents_false_prefix_match():
    """Test that prefix matching doesn't allow false matches like /endpoint vs /endpoint-2"""

    # Create a UserAPIKeyAuth with allowed_passthrough_routes
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={"allowed_passthrough_routes": ["/endpoint"]},
    )

    # Test that /endpoint-2 is NOT allowed (not a valid prefix match)
    result = RouteChecks.check_passthrough_route_access(
        route="/endpoint-2",
        user_api_key_dict=valid_token,
    )

    assert result is False

    # Test that /endpoint/something IS allowed (valid prefix match)
    result2 = RouteChecks.check_passthrough_route_access(
        route="/endpoint/something",
        user_api_key_dict=valid_token,
    )

    assert result2 is True


def test_check_passthrough_route_access_empty_list():
    """Test that empty allowed_passthrough_routes list denies all routes"""

    # Create a UserAPIKeyAuth with empty allowed_passthrough_routes
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        metadata={"allowed_passthrough_routes": []},
    )

    # Test that route is denied
    result = RouteChecks.check_passthrough_route_access(
        route="/any-endpoint",
        user_api_key_dict=valid_token,
    )

    assert result is False


@pytest.mark.parametrize(
    "key_routes",
    [
        pytest.param("/custom-endpoint", id="bare_string"),
        pytest.param(["/custom-endpoint", None], id="null_entry_after_a_match"),
        pytest.param(5, id="number"),
        pytest.param(object(), id="unconvertible_object"),
    ],
)
def test_a_malformed_key_list_grants_nothing_and_shadows_the_team_list(key_routes: object) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        metadata={"allowed_passthrough_routes": key_routes},
        team_metadata={"allowed_passthrough_routes": ["/custom-endpoint"]},
    )

    assert (
        RouteChecks.check_passthrough_route_access(route="/custom-endpoint/x", user_api_key_dict=valid_token) is False
    )


@pytest.mark.parametrize(
    "key_routes",
    [
        pytest.param([], id="empty_list"),
        pytest.param("", id="empty_string"),
        pytest.param(0, id="zero"),
        pytest.param(False, id="false"),
        pytest.param({}, id="empty_dict"),
    ],
)
def test_an_empty_key_list_falls_back_to_the_team_list(key_routes: object) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        metadata={"allowed_passthrough_routes": key_routes},
        team_metadata={"allowed_passthrough_routes": ["/custom-endpoint"]},
    )

    assert RouteChecks.check_passthrough_route_access(route="/custom-endpoint/x", user_api_key_dict=valid_token) is True


@pytest.mark.parametrize(
    "route",
    [
        "/videos",
        "/v1/videos",
        "/videos/video_123",
        "/v1/videos/video_123",
        "/videos/video_123/content",
        "/v1/videos/video_123/content",
        "/videos/video_123/remix",
        "/v1/videos/video_123/remix",
    ],
)
def test_videos_route_is_llm_api_route(route):
    """Test that video routes are recognized as LLM API routes"""

    # Test that all video routes are recognized as LLM API routes
    assert RouteChecks.is_llm_api_route(route) is True


@pytest.mark.parametrize(
    "route",
    [
        "/containers",
        "/v1/containers",
        "/containers/container_123",
        "/v1/containers/container_123",
        "/containers/container_123/files",
        "/v1/containers/container_123/files",
        "/containers/container_123/files/file_456",
        "/v1/containers/container_123/files/file_456",
    ],
)
def test_containers_routes_are_llm_api_routes(route):
    """Test that container routes are recognized as LLM API routes"""

    assert RouteChecks.is_llm_api_route(route) is True


@pytest.mark.parametrize(
    "route",
    [
        "/rag/ingest",
        "/v1/rag/ingest",
        "/rag/query",
        "/v1/rag/query",
    ],
)
def test_rag_routes_are_llm_api_routes(route):
    """Test that RAG routes are recognized as LLM API routes (internal_user_viewer can access)"""

    assert RouteChecks.is_llm_api_route(route) is True


def test_rag_routes_accessible_to_internal_user_viewer():
    """
    Test that internal_user_viewer can access RAG routes (/rag/ingest, /rag/query).

    internal_user_viewer should be able to call RAG endpoints like chat/completions
    since they are LLM API routes. For /rag/ingest, they can only add to existing
    vector stores (enforced in the endpoint).
    """

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    )

    for route in ["/rag/ingest", "/v1/rag/ingest", "/rag/query", "/v1/rag/query"]:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
            route=route,
            request=MagicMock(spec=Request),
            valid_token=valid_token,
            request_data={},
        )


@pytest.mark.parametrize(
    "route",
    [
        "/vector_stores/vs_123",
        "/v1/vector_stores/vs_123",
        "/vector_stores/vs_123/search",
        "/v1/vector_stores/vs_123/search",
        "/vector_stores/vs_123/files",
        "/v1/vector_stores/vs_123/files",
    ],
)
def test_vector_store_routes_are_llm_api_routes(route):
    """Retrieve/update/delete on a single vector store must classify as LLM API routes.

    Regression for the missing bare `/v1/vector_stores/{vector_store_id}` entry in
    `openai_routes` that left retrieve/update/delete blocked for internal roles
    while `/search` and `/files` sub-routes worked.
    """

    assert RouteChecks.is_llm_api_route(route) is True


@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
@pytest.mark.parametrize(
    "method, route",
    [
        ("GET", "/v1/vector_stores/vs_123"),
        ("POST", "/v1/vector_stores/vs_123"),
        ("DELETE", "/v1/vector_stores/vs_123"),
    ],
)
def test_vector_store_crud_accessible_to_internal_roles(user_role, method, route):
    """Internal user and internal viewer must reach vector store retrieve/update/delete.

    Object-level access is still gated by `assert_user_can_access_vector_store`;
    this only verifies the route gate no longer 403s these roles.
    """

    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=user_role)
    request = MagicMock(spec=Request)
    request.method = method
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=LiteLLM_UserTable(user_id="test_user", user_role=user_role),
        _user_role=user_role,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


def test_videos_route_accessible_to_internal_users():
    """
    Test that internal users can access the videos routes.

    This test verifies the fix for issue #16470:
    https://github.com/BerriAI/litellm/issues/16470

    Videos routes should be accessible to internal_user role since video generation
    is a legitimate user feature, not a management/admin-only feature.
    """

    # Create an internal user object
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )

    # Create an internal user API key auth
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )

    # Create a mock request
    request = MagicMock(spec=Request)
    request.query_params = {}

    # Test that calling /v1/videos route does NOT raise an exception
    # Since videos is now in openai_routes, it should be accessible to internal users
    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/v1/videos",
            request=request,
            valid_token=valid_token,
            request_data={"model": "sora-2", "prompt": "test video"},
        )
        # If no exception is raised, the test passes
    except Exception as e:
        pytest.fail(f"Internal user should be able to access /v1/videos route. Got error: {e!s}")


def test_videos_route_with_virtual_key_llm_api_routes():
    """Test that virtual keys with llm_api_routes permission can access videos endpoints"""

    # Create a virtual key with llm_api_routes permission
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["llm_api_routes"],
    )

    # Test that all video routes are accessible
    test_routes = [
        "/v1/videos",
        "/videos",
        "/v1/videos/video_123",
        "/videos/video_123/content",
        "/v1/videos/video_123/remix",
    ]

    for route in test_routes:
        result = RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=valid_token)
        assert result is True, f"Virtual key with llm_api_routes should be able to access {route}"


def test_non_proxy_admin_wildcard_allowed_routes():
    """Test that nonproxy admin users can still use wildcard routes"""

    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )

    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        allowed_routes=["/scim/*"],
    )

    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route="/scim/v2/Users",
        request=request,
        valid_token=valid_token,
        request_data={},
    )


def test_proxy_admin_viewer_can_access_global_spend_tags():
    """
    Test that proxy_admin_viewer can access /global/spend/tags endpoint.

    This test verifies the fix for the issue where proxy_admin_viewer was getting
    403 errors when trying to access /global/spend/tags endpoint.

    Related: Slack thread from 10/9/2025 - Erik Kristensen reported this issue.
    proxy_admin_viewer role should have access to "view all spend" endpoints.
    """

    # Create a proxy admin viewer user object
    user_obj = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )

    # Create a proxy admin viewer user API key auth
    valid_token = UserAPIKeyAuth(
        user_id="viewer_user",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )

    # Create a mock request
    request = MagicMock(spec=Request)
    request.query_params = {"start_date": "2025-05-12", "end_date": "2025-10-09"}

    # Test that calling /global/spend/tags route does NOT raise an exception
    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            route="/global/spend/tags",
            request=request,
            valid_token=valid_token,
            request_data={},
        )
        # If no exception is raised, the test passes
    except Exception as e:
        pytest.fail(f"proxy_admin_viewer should be able to access /global/spend/tags route. Got error: {e!s}")


# Routes returning proxy-wide spend across every team / customer / api_key.
# Sourced from `LiteLLMRoutes.global_spend_tracking_routes` so any future
# additions to that list are exercised by these tests automatically.

GLOBAL_SPEND_ROUTES = LiteLLMRoutes.global_spend_tracking_routes.value


@pytest.mark.parametrize("route", GLOBAL_SPEND_ROUTES)
def test_internal_user_blocked_from_global_spend_routes(route):
    """
    Non-admin INTERNAL_USER role must NOT be able to read proxy-wide spend.
    These routes return spend across every team, customer, and api_key.
    """
    user_obj = LiteLLM_UserTable(
        user_id="internal_user",
        user_email="user@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="internal_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update") as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    assert "Only proxy admin" in str(exc_info.value)


@pytest.mark.parametrize("route", GLOBAL_SPEND_ROUTES)
def test_internal_user_view_only_blocked_from_global_spend_routes(route):
    """
    INTERNAL_USER_VIEW_ONLY must also be blocked from proxy-wide spend routes.
    """
    user_obj = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="viewer_user",
        user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update") as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    assert "Only proxy admin" in str(exc_info.value)


@pytest.mark.parametrize("route", GLOBAL_SPEND_ROUTES)
def test_proxy_admin_viewer_can_access_all_global_spend_routes(route):
    """
    PROXY_ADMIN_VIEW_ONLY ("view all keys, view all spend") must retain access
    to every route in `global_spend_tracking_routes`.
    """
    user_obj = LiteLLM_UserTable(
        user_id="admin_viewer",
        user_email="admin_viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="admin_viewer",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


@pytest.mark.parametrize("route", GLOBAL_SPEND_ROUTES)
def test_get_spend_routes_permission_keeps_access_for_internal_user(route):
    """
    A key minted with the `get_spend_routes` permission is an explicit
    admin opt-in and must continue to grant access even though the caller's
    role would otherwise be blocked.
    """
    user_obj = LiteLLM_UserTable(
        user_id="internal_user_with_permission",
        user_email="user@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="internal_user_with_permission",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        permissions={"get_spend_routes": True},
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


@pytest.mark.parametrize("route", ["/audit", "/audit/some-log-id"])
def test_proxy_admin_viewer_can_access_audit_logs(route):
    """
    Test that proxy_admin_viewer can access /audit endpoints.

    Admin viewers should be able to view audit logs since these are read-only.
    """

    user_obj = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )

    valid_token = UserAPIKeyAuth(
        user_id="viewer_user",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )

    request = MagicMock(spec=Request)
    request.query_params = {}

    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    except Exception as e:
        pytest.fail(f"proxy_admin_viewer should be able to access {route} route. Got error: {e!s}")


# ── Admin Viewer parity: Logs page endpoints ──────────────────────────────────
#
# The Admin Viewer (PROXY_ADMIN_VIEW_ONLY) role is documented as
# "view all keys, view all spend" and follows a read-parity-with-Proxy-Admin
# rule. The UI Logs page is the most user-visible failure mode: filtering and
# log details break entirely when these routes are blocked at the route_checks
# layer, even though the underlying handlers already gate on PROXY_ADMIN_VIEW_ONLY.
#
# Each route below corresponds to a network call made by the Logs page
# (litellm/ui/litellm-dashboard/src/components/logs/) — see the comment on each.
ADMIN_VIEWER_LOGS_PAGE_ROUTES = [
    # Main paginated log list — uiSpendLogsCall in request/useLogFilterLogic.ts & index.tsx
    "/spend/logs/ui",
    # Single-log detail drawer — fetched on row click in LogDetailsDrawer
    "/spend/logs/ui/abc-request-id",
    # Multi-call session drawer — sessionSpendLogsCall in LogDetailsDrawer
    "/spend/logs/session/ui",
    # End User filter dropdown — allEndUsersCall in index.tsx
    "/customer/list",
    "/customer/info",
    # Cost estimation — used by some log views
    "/cost/estimate",
    # Public spend logs / spend tracking routes that admin viewer should read
    "/spend/logs",
    "/spend/logs/v2",
    "/spend/keys",
    "/spend/users",
    "/spend/tags",
    "/spend/calculate",
]


@pytest.mark.parametrize("route", ADMIN_VIEWER_LOGS_PAGE_ROUTES)
def test_proxy_admin_viewer_can_access_logs_page_endpoints(route):
    """
    PROXY_ADMIN_VIEW_ONLY must pass route_checks for every endpoint the UI
    Logs page depends on. Without these, the page renders empty / errors.
    """
    user_obj = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="viewer_user",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    except Exception as e:
        pytest.fail(f"proxy_admin_viewer should be able to access {route}. Got error: {e!s}")


@pytest.mark.parametrize(
    "user_role",
    [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY],
)
def test_internal_user_can_access_logs_drawer_detail_route(user_role):
    """
    The Logs drawer detail fetch (GET /spend/logs/ui/{request_id}) must pass
    route_checks for plain internal users, not just admins — the handler
    itself already self-authorizes row ownership via
    _assert_user_can_view_request_id.
    """
    route = "/spend/logs/ui/abc-request-id"
    user_obj = LiteLLM_UserTable(
        user_id="internal_user",
        user_email="user@example.com",
        user_role=user_role.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="internal_user",
        user_role=user_role.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=user_role.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    except Exception as e:
        pytest.fail(f"{user_role.value} should be able to access {route}. Got error: {e!s}")


@pytest.mark.parametrize(
    "route_group_name",
    [
        "spend_tracking_routes",
        "internal_user_routes",
        "internal_user_view_only_routes",
        "admin_viewer_routes",
        "org_admin_allowed_routes",
    ],
)
def test_logs_drawer_detail_route_in_every_route_group(route_group_name):
    """
    /spend/logs/ui/{request_id} must be reachable through
    RouteChecks.check_route_access under each role's own route group, so a
    partial revert (removing the route from `spend_tracking_routes` while
    leaving `non_proxy_admin_allowed_routes_check` alone) is also caught.
    """
    from litellm.proxy._types import LiteLLMRoutes

    allowed_routes = getattr(LiteLLMRoutes, route_group_name).value
    assert RouteChecks.check_route_access(route="/spend/logs/ui/req-34099", allowed_routes=allowed_routes)
    assert RouteChecks.check_route_access(route="/spend/logs/ui/resp/3fef/e14e", allowed_routes=allowed_routes)


def test_logs_drawer_detail_route_allowed_for_scoped_virtual_key():
    """
    A virtual key scoped to `allowed_routes=["spend_tracking_routes"]` must be
    able to reach the Logs drawer detail route.
    """
    valid_token = UserAPIKeyAuth(
        user_id="scoped_key_user",
        allowed_routes=["spend_tracking_routes"],
    )
    assert RouteChecks.is_virtual_key_allowed_to_call_route(route="/spend/logs/ui/req-34099", valid_token=valid_token)


@pytest.mark.parametrize("route", ADMIN_VIEWER_LOGS_PAGE_ROUTES)
def test_internal_user_blocked_from_admin_viewer_logs_routes(route):
    """
    The Logs-page route opening above must NOT also widen access for
    INTERNAL_USER. Plain internal users still see only their own logs and
    must be blocked from proxy-wide spend tracking + customer routes.
    """
    user_obj = LiteLLM_UserTable(
        user_id="internal_user",
        user_email="user@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="internal_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    # Routes already in `spend_tracking_routes` (which is part of
    # `internal_user_routes`) are intentionally accessible to internal users
    # for their own scoped spend — those handlers enforce per-user filtering.
    # /cost/estimate is similarly per-user. The /customer/* routes are
    # admin-only.
    INTERNAL_USER_BLOCKED_SUBSET = {
        "/customer/list",
        "/customer/info",
    }
    if route not in INTERNAL_USER_BLOCKED_SUBSET:
        return

    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update") as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    assert "Only proxy admin" in str(exc_info.value)


# ── Admin Viewer parity: Settings/observability read endpoints ────────────────
#
# These are GET endpoints accessible to PROXY_ADMIN that the UI exposes to
# admin viewers via sidebar items gated by `all_admin_roles` (which includes
# proxy_admin_viewer). Without these, the Logging & Alerts, Caching, Budgets,
# and Admin Settings pages break for admin viewers.
ADMIN_VIEWER_SETTINGS_ROUTES = [
    # Logging & Alerts page
    "/callbacks/list",
    "/callbacks/configs",
    "/get/config/callbacks",
    "/alerting/settings",
    # Admin Settings / Router Settings pages
    "/config/list",
    "/config/field/info",
    # Budgets page
    "/budget/list",
    "/management/v1/budgets",
    "/budget/settings",
    # Invitation viewing (admin viewer cannot create/delete; can read)
    "/invitation/info",
    # Guardrails / Policies pages (read-only views)
    "/guardrails/list",
    "/v2/guardrails/list",
    "/guardrails/submissions",
    "/guardrails/submissions/some-guardrail-id",
    "/guardrails/usage/overview",
    "/policies/attachments/list",
    # MCP semantic filter settings (read)
    "/get/mcp_semantic_filter_settings",
    # Model cost map (read-only status / source)
    "/schedule/model_cost_map_reload/status",
    "/model/cost_map/source",
]


@pytest.mark.parametrize("route", ADMIN_VIEWER_SETTINGS_ROUTES)
def test_proxy_admin_viewer_can_access_settings_read_endpoints(route):
    """
    PROXY_ADMIN_VIEW_ONLY must pass route_checks for the read-only
    settings/observability endpoints exposed in admin-only sidebar groups.
    """
    user_obj = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="viewer_user",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    except Exception as e:
        pytest.fail(f"proxy_admin_viewer should be able to access {route}. Got error: {e!s}")


# ── Admin Viewer parity: default-allow GET semantics ─────────────────────────
#
# The route-check layer is structured to default-allow safe HTTP methods
# (GET / HEAD / OPTIONS) for PROXY_ADMIN_VIEW_ONLY. This eliminates the
# whack-a-mole where every newly-added GET endpoint silently 403'd until
# someone remembered to add it to admin_viewer_routes.
#
# These tests pin the new contract:
#   - Any GET endpoint not on the LLM/inference path is readable.
#   - Any unsafe method (POST/PUT/PATCH/DELETE) outside the explicit allow
#     sets is still 403.

# Routes the user reported as broken in production — they're in disparate
# corners of the codebase and represent the long tail of GETs we'd otherwise
# need to enumerate manually. Default-allow makes them all work.
ADMIN_VIEWER_REPORTED_GET_ROUTES = [
    "/health/latest",
    "/credentials",
    "/model/model-pods-1/kubernetes_pods",
    "/v1/mcp/network/client-ip",
    "/claude-code/plugins",
    "/policy/templates",
    # Routes we already had to enumerate manually (regression coverage).
    "/spend/logs/ui",
    "/customer/list",
    "/guardrails/list",
    "/policies/attachments/list",
    # Hypothetical future GETs — must not require an allowlist entry.
    "/some/future/read/endpoint",
    "/another/admin-tool/status",
]


@pytest.mark.parametrize("route", ADMIN_VIEWER_REPORTED_GET_ROUTES)
def test_proxy_admin_viewer_default_allows_any_get(route):
    """
    PROXY_ADMIN_VIEW_ONLY must be able to GET any non-inference endpoint.

    This is a structural guarantee: the route-check defaults to allow for
    safe HTTP methods so we don't have to maintain an explicit allowlist.
    """
    user_obj = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="viewer_user",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    request = MagicMock(spec=Request)
    request.method = "GET"
    request.query_params = {}
    request.url = MagicMock()
    request.url.path = route

    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    except Exception as e:
        pytest.fail(f"proxy_admin_viewer GET should default-allow {route!r}. Got: {e}")


@pytest.mark.parametrize(
    "route",
    [
        # Random path that isn't in any allowlist — POST must still 403.
        "/some/future/write/endpoint",
        # Hard-blocked write routes.
        "/user/new",
        "/team/new",
        "/key/generate",
        "/model/new",
    ],
)
def test_proxy_admin_viewer_post_blocked_outside_allowlists(route):
    """
    Default-allow only applies to safe HTTP methods. POST/PUT/PATCH/DELETE
    on a route not in any allow set must still 403.
    """
    user_obj = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="viewer_user",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.query_params = {}

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    assert exc_info.value.status_code == 403


@pytest.mark.parametrize("route", ("/lens/traces/findings", "/lens/example/runs"), ids=("read", "write"))
def test_admin_viewer_delegates_lens_authorization_to_service(route: str) -> None:
    request: Final = Request({"type": "http", "method": "POST", "path": route, "query_string": b""})
    auth: Final = UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)

    assert not RouteChecks.is_llm_api_route(route)

    assert (
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=LiteLLM_UserTable(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY),
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            route=route,
            request=request,
            valid_token=auth,
            request_data={},
        )
        is None
    )


# ── Admin Viewer: management_routes write endpoints stay blocked ─────────────
#
# `management_routes` is a mix of reads (info/list, handled via the safe-method
# branch — GET) and writes. The route_checks layer must NOT blanket-allow the
# whole set on POST — that would let Admin Viewer mutate teams, JWT mappings,
# and bulk-update keys, violating the "no writes, ever" rule.
#
# These cases pin the gap closed (Greptile P1 review, 2026-04-30).
ADMIN_VIEWER_MANAGEMENT_ROUTE_WRITES = [
    # Team writes
    "/team/block",
    "/team/unblock",
    "/team/permissions_update",
    # JWT key mapping writes
    "/jwt/key/mapping/new",
    "/jwt/key/mapping/update",
    "/jwt/key/mapping/delete",
    # Key writes (existing _ADMIN_VIEWER_BLOCKED_WRITE_ROUTES doesn't list bulk
    # update or per-key reset-spend, so the management_routes fallback was the
    # only thing keeping them out — and it was permissive, not restrictive).
    "/key/bulk_update",
    "/key/some-key-id/reset_spend",
]


@pytest.mark.parametrize("route", ADMIN_VIEWER_MANAGEMENT_ROUTE_WRITES)
def test_proxy_admin_viewer_post_blocked_for_management_route_writes(route):
    """
    Admin Viewer must be blocked on POST to write endpoints in
    `management_routes`, even when the specific route is not in
    `_ADMIN_VIEWER_BLOCKED_WRITE_ROUTES`.
    """
    user_obj = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="viewer_user",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.query_params = {}

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    assert exc_info.value.status_code == 403


class TestModelsRouteExemptFromDisableLLMEndpoints:
    """
    Test that /models and /v1/models are exempt from DISABLE_LLM_API_ENDPOINTS.

    When DISABLE_LLM_API_ENDPOINTS is set, inference routes like /v1/chat/completions
    should be blocked, but /models and /v1/models should remain accessible because
    they are read-only model listing routes needed by the Admin UI.

    Relevant issue: https://github.com/BerriAI/litellm/issues/new (UI breaks with DISABLE_LLM_ENDPOINTS)
    """

    def _get_enterprise_route_checks(self):
        """Import EnterpriseRouteChecks from the local enterprise source file."""
        import importlib.util

        local_file = os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "..",
            "..",
            "litellm",
            "enterprise",
            "litellm_enterprise",
            "proxy",
            "auth",
            "route_checks.py",
        )
        local_file = os.path.abspath(local_file)

        spec = importlib.util.spec_from_file_location("local_enterprise_route_checks", local_file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.EnterpriseRouteChecks

    @patch("litellm.proxy.proxy_server.premium_user", True)
    def test_should_models_route_allowed_when_llm_api_disabled(self):
        """Test that /models is allowed even when LLM API routes are disabled"""
        EnterpriseRouteChecks = self._get_enterprise_route_checks()

        with (
            patch.object(EnterpriseRouteChecks, "is_llm_api_route_disabled", return_value=True),
            patch.object(
                EnterpriseRouteChecks,
                "is_management_routes_disabled",
                return_value=False,
            ),
        ):
            # /models should NOT raise - it's exempt
            EnterpriseRouteChecks.should_call_route("/models")

    @patch("litellm.proxy.proxy_server.premium_user", True)
    def test_should_v1_models_route_allowed_when_llm_api_disabled(self):
        """Test that /v1/models is allowed even when LLM API routes are disabled"""
        EnterpriseRouteChecks = self._get_enterprise_route_checks()

        with (
            patch.object(EnterpriseRouteChecks, "is_llm_api_route_disabled", return_value=True),
            patch.object(
                EnterpriseRouteChecks,
                "is_management_routes_disabled",
                return_value=False,
            ),
        ):
            # /v1/models should NOT raise - it's exempt
            EnterpriseRouteChecks.should_call_route("/v1/models")

    @patch("litellm.proxy.proxy_server.premium_user", True)
    def test_should_chat_completions_still_blocked_when_llm_api_disabled(self):
        """Test that non-exempt LLM routes like /v1/chat/completions are still blocked"""
        EnterpriseRouteChecks = self._get_enterprise_route_checks()

        with (
            patch.object(EnterpriseRouteChecks, "is_llm_api_route_disabled", return_value=True),
            patch.object(
                EnterpriseRouteChecks,
                "is_management_routes_disabled",
                return_value=False,
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                EnterpriseRouteChecks.should_call_route("/v1/chat/completions")

            assert exc_info.value.status_code == 403
            assert "LLM API routes are disabled for this instance." in str(exc_info.value.detail)

    @patch("litellm.proxy.proxy_server.premium_user", True)
    def test_should_embeddings_still_blocked_when_llm_api_disabled(self):
        """Test that /v1/embeddings is still blocked when LLM API routes are disabled"""
        EnterpriseRouteChecks = self._get_enterprise_route_checks()

        with (
            patch.object(EnterpriseRouteChecks, "is_llm_api_route_disabled", return_value=True),
            patch.object(
                EnterpriseRouteChecks,
                "is_management_routes_disabled",
                return_value=False,
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                EnterpriseRouteChecks.should_call_route("/v1/embeddings")

            assert exc_info.value.status_code == 403

    @patch("litellm.proxy.proxy_server.premium_user", True)
    def test_should_models_route_allowed_when_llm_api_not_disabled(self):
        """Test that /models works normally when LLM API routes are not disabled"""
        EnterpriseRouteChecks = self._get_enterprise_route_checks()

        with (
            patch.object(EnterpriseRouteChecks, "is_llm_api_route_disabled", return_value=False),
            patch.object(
                EnterpriseRouteChecks,
                "is_management_routes_disabled",
                return_value=False,
            ),
        ):
            # Should not raise
            EnterpriseRouteChecks.should_call_route("/models")
            EnterpriseRouteChecks.should_call_route("/v1/models")


def test_route_in_additional_public_routes_wildcard_match():
    """
    Test that route_in_additonal_public_routes supports wildcard patterns.
    """
    from litellm.proxy.auth.auth_utils import route_in_additonal_public_routes

    with (
        patch("litellm.proxy.proxy_server.general_settings", {"public_routes": ["/api/*"]}),
        patch("litellm.proxy.proxy_server.premium_user", True),
    ):
        # Wildcard should match subpaths
        assert route_in_additonal_public_routes("/api/users") is True
        assert route_in_additonal_public_routes("/api/users/123") is True
        # Should not match different prefix
        assert route_in_additonal_public_routes("/other/path") is False


@pytest.mark.parametrize(
    ("public_route", "route", "expected"),
    [
        ("/v1/models*", "/v1/models/gpt-4o", True),
        ("/v1/models*", "/v1/models/gemini-text:generateContent", False),
        ("/v1/models/*", "/v1/models/gemini-text:streamGenerateContent", False),
        ("/v1/model*", "/v1/models/gpt-4o", True),
        ("/v1/model*", "/v1/models/gemini-text:generateContent", False),
        ("/v1/m*", "/v1/models/gemini-text:streamGenerateContent", False),
        ("/v1*", "/v1/models/gemini-text:generateContent", True),
        ("/v1/models/{model_id}", "/v1/models/gemini-text:countTokens", False),
        ("/v1/models/gemini-text:generateContent", "/v1/models/gemini-text:generateContent", True),
        ("/v1/*", "/v1/models/gemini-text:generateContent", True),
    ],
)
def test_route_in_additional_public_routes_keeps_models_grants_off_gemini_v1(public_route, route, expected):
    from litellm.proxy.auth.auth_utils import route_in_additonal_public_routes

    with (
        patch("litellm.proxy.proxy_server.general_settings", {"public_routes": [public_route]}),
        patch("litellm.proxy.proxy_server.premium_user", True),
    ):
        assert route_in_additonal_public_routes(route) is expected


def test_route_in_additional_public_routes_exact_match():
    """
    Test that route_in_additonal_public_routes supports exact matches.
    """
    from litellm.proxy.auth.auth_utils import route_in_additonal_public_routes

    with (
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"public_routes": ["/health", "/status"]},
        ),
        patch("litellm.proxy.proxy_server.premium_user", True),
    ):
        # Exact matches should work
        assert route_in_additonal_public_routes("/health") is True
        assert route_in_additonal_public_routes("/status") is True
        # Non-matching routes should fail
        assert route_in_additonal_public_routes("/other") is False


@pytest.mark.parametrize(
    "malformed_public_routes",
    ["/models*", "/spend/calculate", ["/api/users", 5], {"/api/users": True}],
    ids=["wildcard_string", "plain_string", "list_with_non_string_entry", "mapping"],
)
@pytest.mark.parametrize("route", ["/api/users", "/spend", "/v1/chat/completions", "/models"])
def test_route_in_additional_public_routes_malformed_value_grants_nothing(
    malformed_public_routes: object, route: str
) -> None:
    from litellm.proxy.auth.auth_utils import route_in_additonal_public_routes

    with (
        patch("litellm.proxy.proxy_server.general_settings", {"public_routes": malformed_public_routes}),
        patch("litellm.proxy.proxy_server.premium_user", True),
    ):
        assert route_in_additonal_public_routes(route) is False


def test_route_in_additional_public_routes_warns_once_about_a_malformed_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from litellm.proxy.auth.auth_utils import route_in_additonal_public_routes

    malformed: Final = "/only-in-the-warning-test*"
    with (
        patch("litellm.proxy.proxy_server.general_settings", {"public_routes": malformed}),
        patch("litellm.proxy.proxy_server.premium_user", True),
        caplog.at_level("WARNING", logger="LiteLLM Proxy"),
    ):
        for route in ("/models", "/api/users", "/models"):
            route_in_additonal_public_routes(route)

    warnings: Final = [record for record in caplog.records if repr(malformed) in record.getMessage()]
    assert len(warnings) == 1
    assert "must be a list of route strings" in warnings[0].getMessage()


@pytest.mark.parametrize("general_settings", [{}, {"public_routes": None}, {"public_routes": ["/models*"]}])
def test_route_in_additional_public_routes_logs_nothing_for_an_unset_or_valid_value(
    general_settings: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy.auth.auth_utils import route_in_additonal_public_routes

    with (
        patch("litellm.proxy.proxy_server.general_settings", general_settings),
        patch("litellm.proxy.proxy_server.premium_user", True),
        caplog.at_level("WARNING", logger="LiteLLM Proxy"),
    ):
        route_in_additonal_public_routes("/api/users")

    assert not [record for record in caplog.records if "public_routes" in record.getMessage()]


def _yield_models_route() -> Iterator[str]:
    yield "/models*"


PUBLIC_ROUTES_SHAPES: Final[tuple[tuple[str, Callable[[], object], bool], ...]] = (
    ("list", lambda: ["/models*"], True),
    ("tuple", lambda: ("/models*",), True),
    ("set", lambda: {"/models*"}, True),
    ("deque", lambda: deque(["/models*"]), True),
    ("list_of_bytes", lambda: [b"/models*"], True),
    ("string", lambda: "/models*", False),
    ("bytes", lambda: b"/models*", False),
    ("mapping", lambda: {"/models*": True}, False),
    ("dict_keys", lambda: {"/models*": True}.keys(), False),
    ("dict_values", lambda: {"key": "/models*"}.values(), False),
    ("generator", _yield_models_route, False),
    ("iterator", lambda: iter(["/models*"]), False),
    ("list_of_bytearray", lambda: [bytearray(b"/models*")], False),
    ("list_with_number", lambda: ["/models*", 5], False),
    ("list_with_none", lambda: ["/models*", None], False),
    ("nested_list", lambda: [["/models*"]], False),
)


@pytest.mark.parametrize(
    ("make_public_routes", "public"),
    [(make, public) for _, make, public in PUBLIC_ROUTES_SHAPES],
    ids=[name for name, _, _ in PUBLIC_ROUTES_SHAPES],
)
def test_route_in_additional_public_routes_reads_each_shape_like_the_rust_plan(
    make_public_routes: Callable[[], object], public: bool
) -> None:
    from litellm.proxy.auth import core
    from litellm.proxy.auth.auth_utils import route_in_additonal_public_routes
    from litellm.rust_bridge._rust import RustAuth, RustAuthSettings

    settings: Final = RustAuthSettings(
        {"public_routes": make_public_routes()}, None, core.HostFacts(master_key=None, premium=True, has_db=True)
    )
    with (
        patch("litellm.proxy.proxy_server.general_settings", {"public_routes": make_public_routes()}),
        patch("litellm.proxy.proxy_server.premium_user", True),
    ):
        assert route_in_additonal_public_routes("/models") is public
    assert RustAuth.is_public_route("/models", settings) is public


def test_internal_user_can_access_key_reset_spend_route():
    """
    Regression test: team admins (role=internal_user) should pass the route-level
    check for /key/{hash}/reset_spend. The endpoint itself enforces team admin status.
    """
    user_obj = LiteLLM_UserTable(
        user_id="team-admin-user",
        user_email="teamadmin@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="team-admin-user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    key_hash = "baec26d2901589fe9fec76610e6e2be4895cdd8e19b3ada9a4fa2eb85e1901ae"
    route = f"/key/{key_hash}/reset_spend"

    # Should not raise — the route-level check must pass for team admins
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


def test_non_admin_non_team_admin_cannot_access_config_update_but_can_attempt_reset_spend():
    """
    An internal_user passes the route check for /key/{hash}/reset_spend
    (authorization is deferred to the endpoint), but is still blocked from
    admin-only routes like /config/update.
    """
    user_obj = LiteLLM_UserTable(
        user_id="regular-user",
        user_email="user@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="regular-user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    key_hash = "baec26d2901589fe9fec76610e6e2be4895cdd8e19b3ada9a4fa2eb85e1901ae"

    # /key/{hash}/reset_spend passes the route check for internal_user
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route=f"/key/{key_hash}/reset_spend",
        request=request,
        valid_token=valid_token,
        request_data={},
    )

    # /config/update is still blocked
    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update") as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/config/update",
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    assert "Only proxy admin can be used to generate" in str(exc_info.value)


@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
@pytest.mark.parametrize("route", ["/tag/list", "/tag/daily/activity"])
def test_internal_users_can_access_scoped_tag_usage_routes(user_role, route):
    """
    Internal users can read tag usage endpoints because the endpoint handlers
    scope results to the caller's own keys.
    """
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=user_role,
    )
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=user_role,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=user_role,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    ],
)
def test_available_roles_accessible_to_non_admin_users(user_role):
    """
    /user/available_roles is read-only role metadata that any authenticated user
    (including org admins and team admins) needs when inviting users. It should
    pass the route check for all non-proxy-admin roles without requiring an
    organization_id in the request body.
    """
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=user_role,
    )
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=user_role,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    # Should not raise — /user/available_roles is in self_managed_routes
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=user_role,
        route="/user/available_roles",
        request=request,
        valid_token=valid_token,
        request_data={},
    )


# ── user_is_org_admin tests ──────────────────────────────────────────────────


def _make_org_admin_user(org_id: str) -> LiteLLM_UserTable:
    membership = LiteLLM_OrganizationMembershipTable(
        user_id="org-admin-user",
        organization_id=org_id,
        user_role=LitellmUserRoles.ORG_ADMIN.value,
        created_at=datetime(2024, 1, 1),
        updated_at=datetime(2024, 1, 1),
    )
    return LiteLLM_UserTable(
        user_id="org-admin-user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        organization_memberships=[membership],
    )


def test_user_is_org_admin_with_organizations_list():
    """Org admin can be identified via the `organizations` list field (used by /user/new)."""
    user_obj = _make_org_admin_user("org-1")
    assert user_is_org_admin({"organizations": ["org-1"]}, user_obj) is True


def test_user_is_org_admin_with_singular_organization_id():
    """Backward-compat: org admin can still be identified via singular `organization_id`."""
    user_obj = _make_org_admin_user("org-1")
    assert user_is_org_admin({"organization_id": "org-1"}, user_obj) is True


def test_user_is_org_admin_organizations_list_wrong_org():
    """Non-member of the requested org is not considered an org admin for it."""
    user_obj = _make_org_admin_user("org-2")
    assert user_is_org_admin({"organizations": ["org-1"]}, user_obj) is False


def test_user_is_org_admin_no_org_fields():
    """Returns False when neither `organization_id` nor `organizations` is in the request."""
    user_obj = _make_org_admin_user("org-1")
    assert user_is_org_admin({}, user_obj) is False


def test_non_org_admin_with_organizations_list():
    """A regular internal user is not an org admin even if they are a member of the org."""
    membership = LiteLLM_OrganizationMembershipTable(
        user_id="regular-user",
        organization_id="org-1",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        created_at=datetime(2024, 1, 1),
        updated_at=datetime(2024, 1, 1),
    )
    user_obj = LiteLLM_UserTable(
        user_id="regular-user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        organization_memberships=[membership],
    )
    assert user_is_org_admin({"organizations": ["org-1"]}, user_obj) is False


def test_org_admin_cannot_escalate_to_other_org():
    """Regression: admin of org-A requesting [org-A, org-B] must be rejected."""
    user_obj = _make_org_admin_user("org-A")
    assert user_is_org_admin({"organizations": ["org-A", "org-B"]}, user_obj) is False


def test_org_admin_of_multiple_orgs_can_operate_on_both():
    """Admin of both org-A and org-B can operate on both."""
    memberships = [
        LiteLLM_OrganizationMembershipTable(
            user_id="multi-admin",
            organization_id="org-A",
            user_role=LitellmUserRoles.ORG_ADMIN.value,
            created_at=datetime(2024, 1, 1),
            updated_at=datetime(2024, 1, 1),
        ),
        LiteLLM_OrganizationMembershipTable(
            user_id="multi-admin",
            organization_id="org-B",
            user_role=LitellmUserRoles.ORG_ADMIN.value,
            created_at=datetime(2024, 1, 1),
            updated_at=datetime(2024, 1, 1),
        ),
    ]
    user_obj = LiteLLM_UserTable(
        user_id="multi-admin",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        organization_memberships=memberships,
    )
    assert user_is_org_admin({"organizations": ["org-A", "org-B"]}, user_obj) is True


# ── LIT-4221: /team/update org-context resolution from team_id ────────────────
from litellm.proxy.auth.auth_checks_organization import (
    add_team_org_context_to_request_body,
)
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests


@pytest.mark.asyncio
async def test_add_team_org_context_resolves_org_from_team():
    """For /team/update with only team_id, the target team's org is resolved and
    injected so the org-admin route gate can see it. This is what lets an org
    admin update a team budget from the Hub UI, which sends team_id, not
    organization_id (LIT-4221)."""

    async def fetch(team_id: str):
        assert team_id == "team-1"
        return "org-1"

    out = await add_team_org_context_to_request_body(
        route="/team/update",
        request_body={"team_id": "team-1", "max_budget": 42},
        fetch_team_org_id=fetch,
    )
    assert out == {"team_id": "team-1", "max_budget": 42, "organization_id": "org-1"}


@pytest.mark.asyncio
async def test_add_team_org_context_noop_when_org_id_already_present():
    """If the caller already passed organization_id, no lookup happens and the
    body is returned unchanged."""

    async def fetch(team_id: str):
        raise AssertionError("must not resolve when organization_id is present")

    body = {"team_id": "team-1", "organization_id": "org-explicit"}
    out = await add_team_org_context_to_request_body(route="/team/update", request_body=body, fetch_team_org_id=fetch)
    assert out == body


@pytest.mark.asyncio
async def test_add_team_org_context_noop_for_other_routes():
    """Only /team/update opts into org resolution; other routes are untouched."""

    async def fetch(team_id: str):
        raise AssertionError("must not resolve for a non-opted-in route")

    body = {"team_id": "team-1"}
    out = await add_team_org_context_to_request_body(route="/team/delete", request_body=body, fetch_team_org_id=fetch)
    assert out == body


@pytest.mark.asyncio
async def test_add_team_org_context_noop_when_team_has_no_org():
    """A standalone team (no org) resolves to None, so nothing is injected and
    the org-admin branch stays unreachable (no blanket access)."""

    async def fetch(team_id: str):
        return None

    body = {"team_id": "team-1"}
    out = await add_team_org_context_to_request_body(route="/team/update", request_body=body, fetch_team_org_id=fetch)
    assert out == body


def test_team_update_gate_allows_org_admin_with_resolved_org():
    """Post-resolution (organization_id present), an org admin of that org clears
    the gate for /team/update."""
    user_obj = _make_org_admin_user("org-1")
    valid_token = UserAPIKeyAuth(user_id="org-admin-user", user_role=LitellmUserRoles.INTERNAL_USER.value)
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route="/team/update",
        request=request,
        valid_token=valid_token,
        request_data={"team_id": "team-1", "organization_id": "org-1"},
    )


def test_team_update_gate_admits_internal_user_without_org_context():  # test-quality-ok: the gate's only success signal is not raising; the handler's team-admin 403s are pinned in test_team_endpoints
    """/team/update is self-managed (LIT-5722): the coarse gate admits any authenticated
    caller and update_team resolves proxy, org or team admin itself, then filters team admins
    through the team_admin_editable_team_fields setting. Before that the gate 401'd every
    team admin, which left the handler's team-admin branch unreachable."""
    user_obj = LiteLLM_UserTable(
        user_id="team-admin-user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        organization_memberships=None,
    )
    valid_token = UserAPIKeyAuth(user_id="team-admin-user", user_role=LitellmUserRoles.INTERNAL_USER.value)
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route="/team/update",
        request=request,
        valid_token=valid_token,
        request_data={"team_id": "team-1", "max_budget": 42},
    )


def test_team_update_gate_defers_cross_org_admin_to_the_handler():  # test-quality-ok: the gate's only success signal is not raising; the handler's 403 it defers to is pinned in test_team_endpoints
    """An org admin of a DIFFERENT org clears the coarse gate like any internal user;
    update_team's TeamAccess.strongest_role finds no role on the team and 403s (pinned in
    test_team_endpoints), so there is still no cross-org escalation."""
    user_obj = _make_org_admin_user("org-1")
    valid_token = UserAPIKeyAuth(user_id="org-admin-user", user_role=LitellmUserRoles.INTERNAL_USER.value)
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route="/team/update",
        request=request,
        valid_token=valid_token,
        request_data={"team_id": "team-1", "organization_id": "org-2"},
    )


# ── PATCH /team/{team_id}: same org-context + role reach as POST /team/update ──


@pytest.mark.asyncio
async def test_add_team_org_context_resolves_org_from_path_for_patch_route():
    """PATCH /team/{team_id} carries team_id in the PATH, not the body. The target
    team's org is resolved from the last path segment (identified by the route
    template) and injected, so an org admin of that team's org clears the same gate
    they clear for POST /team/update."""

    async def fetch(team_id: str):
        assert team_id == "team-1"
        return "org-1"

    out = await add_team_org_context_to_request_body(
        route="/team/team-1",
        request_body={"metadata": {"cost_center": "x"}},
        fetch_team_org_id=fetch,
        route_template="/team/{team_id}",
    )
    assert out == {"metadata": {"cost_center": "x"}, "organization_id": "org-1"}


@pytest.mark.asyncio
async def test_add_team_org_context_path_noop_for_team_subresource():
    """A sub-resource like /team/{team_id}/members/me has a different route template,
    so it is not mistaken for the bare team route and no org is injected."""

    async def fetch(team_id: str):
        raise AssertionError("must not resolve for a team sub-resource route")

    body = {"foo": "bar"}
    out = await add_team_org_context_to_request_body(
        route="/team/team-1/members/me",
        request_body=body,
        fetch_team_org_id=fetch,
        route_template="/team/{team_id}/members/me",
    )
    assert out == body


@pytest.mark.asyncio
async def test_add_team_org_context_noop_for_static_team_route():
    """A static sibling route (e.g. POST /team/new) whose resolved path also has the
    single-segment shape has its own template, not /team/{team_id}, so no team lookup
    is attempted — the guard against a spurious DB hit on every /team/<verb> call."""

    async def fetch(team_id: str):
        raise AssertionError("must not resolve for a static /team/<verb> route")

    body = {"team_alias": "new team"}
    out = await add_team_org_context_to_request_body(
        route="/team/new",
        request_body=body,
        fetch_team_org_id=fetch,
        route_template="/team/new",
    )
    assert out == body


def _patch_team_request() -> MagicMock:
    request = MagicMock(spec=Request)
    request.method = "PATCH"
    request.query_params = {}
    return request


def test_patch_team_gate_allows_org_admin_with_resolved_org():
    """Post-resolution, an org admin of the team's org clears the coarse gate for
    PATCH /team/{team_id} — parity with /team/update."""
    user_obj = _make_org_admin_user("org-1")
    valid_token = UserAPIKeyAuth(user_id="org-admin-user", user_role=LitellmUserRoles.INTERNAL_USER.value)

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route="/team/team-1",
        request=_patch_team_request(),
        valid_token=valid_token,
        request_data={"organization_id": "org-1"},
    )


def test_patch_team_gate_rejects_regular_internal_user():
    """A plain internal user (not an org admin) is rejected at the coarse gate for
    PATCH /team/{team_id}, even with the team's org resolved — injection alone is
    not access. Same outcome as /team/update."""
    user_obj = LiteLLM_UserTable(
        user_id="regular-user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        organization_memberships=None,
    )
    valid_token = UserAPIKeyAuth(user_id="regular-user", user_role=LitellmUserRoles.INTERNAL_USER.value)

    with pytest.raises(Exception, match="Only proxy admin can be used to generate"):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/team/team-1",
            request=_patch_team_request(),
            valid_token=valid_token,
            request_data={"organization_id": "org-1"},
        )


def test_patch_team_gate_rejects_cross_org_admin():
    """An org admin of a DIFFERENT org is rejected even after org resolution."""
    user_obj = _make_org_admin_user("org-1")
    valid_token = UserAPIKeyAuth(user_id="org-admin-user", user_role=LitellmUserRoles.INTERNAL_USER.value)

    with pytest.raises(Exception, match="Only proxy admin can be used to generate"):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/team/team-1",
            request=_patch_team_request(),
            valid_token=valid_token,
            request_data={"organization_id": "org-2"},
        )


def test_patch_team_gate_rejects_view_only_admin():
    """A view-only proxy admin cannot PATCH a team (unsafe method), parity with the
    /team/update view-only block."""
    user_obj = LiteLLM_UserTable(
        user_id="viewer",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    valid_token = UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value)

    with pytest.raises(HTTPException):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            route="/team/team-1",
            request=_patch_team_request(),
            valid_token=valid_token,
            request_data={"organization_id": "org-1"},
        )


@pytest.mark.asyncio
async def test_initialize_pass_through_registers_wildcard_for_auth_subpath():
    """
    Test that initialize_pass_through_endpoints registers both base path and
    wildcard path in openai_routes when auth=true and include_subpath=true,
    and that subpath requests pass is_llm_api_route.

    Also verifies:
    - Dedup: calling init twice does not duplicate entries
    - Cleanup: removing the endpoint cleans up openai_routes
    """
    from litellm.proxy._types import LiteLLMRoutes
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        InitPassThroughEndpointHelpers,
        initialize_pass_through_endpoints,
    )

    base_path = "/v1/ocr/nvidia/community/nemoretriever-ocr-v1"
    wildcard_path = base_path + "/*"

    endpoint_config = {
        "path": base_path,
        "target": "https://httpbin.org/post",
        "include_subpath": True,
        "auth": True,
        "headers": {"content-type": "application/json"},
    }

    original_routes = LiteLLMRoutes.openai_routes.value[:]
    try:
        with (
            patch(
                "litellm.proxy.proxy_server.app",
                MagicMock(),
            ),
            patch(
                "litellm.proxy.proxy_server.premium_user",
                True,
            ),
            patch(
                "litellm.proxy.proxy_server.config_passthrough_endpoints",
                None,
            ),
        ):
            await initialize_pass_through_endpoints([endpoint_config])

            # Both base and wildcard paths should be registered
            assert base_path in LiteLLMRoutes.openai_routes.value
            assert wildcard_path in LiteLLMRoutes.openai_routes.value

            # Subpath requests should pass the auth route check
            assert RouteChecks.is_llm_api_route(base_path) is True
            assert RouteChecks.is_llm_api_route(base_path + "/v1/infer") is True

            # Calling init again should not duplicate entries
            await initialize_pass_through_endpoints([endpoint_config])
            assert LiteLLMRoutes.openai_routes.value.count(base_path) == 1
            assert LiteLLMRoutes.openai_routes.value.count(wildcard_path) == 1

            # Removing the endpoint should clean up openai_routes
            # remove_endpoint_routes takes endpoint_id (UUID portion of
            # the route key "{id}:exact:{path}:{methods}")
            registered = InitPassThroughEndpointHelpers.get_all_registered_pass_through_routes()
            endpoint_ids = {k.split(":")[0] for k in registered}
            for eid in endpoint_ids:
                InitPassThroughEndpointHelpers.remove_endpoint_routes(eid)
            assert base_path not in LiteLLMRoutes.openai_routes.value
            assert wildcard_path not in LiteLLMRoutes.openai_routes.value
    finally:
        LiteLLMRoutes.openai_routes.value[:] = original_routes
        # Clean up any routes registered during this test to avoid
        # polluting the module-level _registered_pass_through_routes
        registered = InitPassThroughEndpointHelpers.get_all_registered_pass_through_routes()
        for k in registered:
            InitPassThroughEndpointHelpers.remove_endpoint_routes(k.split(":")[0])


@pytest.mark.parametrize(
    "route",
    [
        "/credentials/by_name/openai",
        "/credentials/openai",
        "/credentials/azure",
        "/credentials/by_name/anthropic",
        "/model/delete/openai",
        "/model/delete/anthropic-prod",
        "/budget/update/bedrock",
        "/user/delete/gemini-user",
    ],
)
def test_provider_name_substring_not_classified_as_llm_route(route):
    """
    Regression: mapped_pass_through_routes used a substring check
    (`_llm_passthrough_route in route`) so any admin-only path whose URL
    happened to contain a provider name (openai, anthropic, azure, …) was
    misclassified as an LLM API route and bypassed the admin gate.

    The fix uses an exact/prefix match so only routes that actually *start*
    with a passthrough prefix are allowed through.
    """
    from litellm.proxy.auth.route_checks import RouteChecks

    assert RouteChecks.is_llm_api_route(route=route) is False, (
        f"{route!r} should NOT be classified as an LLM API route — provider-name substring match bypass"
    )


@pytest.mark.parametrize(
    "route",
    [
        "/openai/v1/chat/completions",
        "/openai",
        "/anthropic/v1/messages",
        "/anthropic",
        "/bedrock/invoke",
        "/azure/openai/deployments/gpt-4/chat/completions",
        "/gemini/v1/models",
        "/vertex-ai/predict",
        "/vertex_ai/predict",
    ],
)
def test_legitimate_passthrough_routes_still_classified_as_llm_route(route):
    """Legitimate passthrough routes must still pass is_llm_api_route."""
    from litellm.proxy.auth.route_checks import RouteChecks

    assert RouteChecks.is_llm_api_route(route=route) is True, f"{route!r} should be classified as an LLM API route"


@pytest.mark.parametrize(
    "route",
    [
        "/search_tools/list",
        "/search_tools/ui/available_providers",
    ],
)
def test_internal_user_can_read_search_tools(route):
    """Regression for LIT-3150: internal users must be able to view search tools,
    the same way they can view vector stores."""
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="user@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


@pytest.mark.parametrize(
    "route",
    [
        "/search_tools",  # create
        "/search_tools/abc123",  # update / delete / get-by-id
        "/search_tools/test_connection",
    ],
)
def test_internal_user_blocked_from_search_tool_writes(route):
    """Read access must not leak the search-tool management write routes to
    internal users; only proxy admins create/update/delete/test them."""
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="user@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update") as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )
    assert "Only proxy admin" in str(exc_info.value)
    assert f"Route={route}" in str(exc_info.value)
    assert "Your role=internal_user" in str(exc_info.value)


@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
def test_non_admin_can_open_vector_store_details(user_role):
    """Regression for LIT-7132: the dashboard lists a vector store via /vector_store/list
    (an LLM API route) but opened it via /vector_store/info, which no non-admin allowlist
    granted, so the route gate 401'd before the handler's per-store access check ran."""
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="user@example.com",
        user_role=user_role,
    )
    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=user_role)
    request = MagicMock(spec=Request)
    request.query_params = {}

    granted = RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=user_role,
        route="/vector_store/info",
        request=request,
        valid_token=valid_token,
        request_data={},
    )
    assert granted is None


@pytest.mark.parametrize(
    "route",
    ["/vector_store/new", "/vector_store/update", "/vector_store/delete"],
)
def test_internal_user_blocked_from_vector_store_writes(route):
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="user@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update"):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )


def test_proxy_admin_viewer_can_read_another_users_info():
    """Admin Viewer has read parity with Proxy Admin, so the /user/info
    key-ownership gate must not apply to it — the Users page reads every row."""
    user_obj = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="viewer_user",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {"user_id": "some_other_user"}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
        route="/user/info",
        request=request,
        valid_token=valid_token,
        request_data={},
    )


def test_internal_user_still_blocked_from_another_users_info():
    """The Admin Viewer carve-out above must stay scoped to that role; internal
    users keep hitting the ownership 403."""
    user_obj = LiteLLM_UserTable(
        user_id="internal_user",
        user_email="user@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token = UserAPIKeyAuth(
        user_id="internal_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    request = MagicMock(spec=Request)
    request.query_params = {"user_id": "some_other_user"}

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/user/info",
            request=request,
            valid_token=valid_token,
            request_data={},
        )

    assert exc_info.value.status_code == 403
    assert "key not allowed to access this user's info" in str(exc_info.value.detail)


def test_internal_user_cannot_access_kubernetes_pod_discovery_route() -> None:
    route: Final = "/model/model-pods-1/kubernetes_pods"
    user_obj: Final = LiteLLM_UserTable(
        user_id="internal_user",
        user_email="user@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    valid_token: Final = UserAPIKeyAuth(
        user_id="internal_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
    )
    request: Final = MagicMock(spec=Request)
    request.method = "GET"
    request.query_params = {}

    assert RouteChecks.is_management_route(route=route)
    with pytest.raises(Exception, match="Only proxy admin can be used"):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )


def test_proxy_admin_viewer_can_access_kubernetes_pod_discovery_route() -> None:
    route: Final = "/model/model-pods-1/kubernetes_pods"
    user_obj: Final = LiteLLM_UserTable(
        user_id="admin_viewer",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    valid_token: Final = UserAPIKeyAuth(
        user_id="admin_viewer",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    request: Final = MagicMock(spec=Request)
    request.method = "GET"
    request.query_params = {}

    assert RouteChecks.is_management_route(route=route)
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


@pytest.mark.parametrize(
    "route",
    [
        "/user/daily/activity",
        "/user/daily/activity/aggregated",
    ],
)
@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
def test_user_daily_activity_routes_reachable_by_non_admin(route, user_role):
    """Both /user/daily/activity and its /aggregated sibling power the default
    "Your Usage" dashboard view, and both handlers self-scope to the caller
    (_user_has_admin_view -> require_caller_user_id_for_non_admin -> 403 on a
    user_id mismatch). self_managed_routes is the ONLY list that grants either
    route to a non-admin, so dropping one from it 401s every internal user's
    main Usage page before the handler ever runs.
    """
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=user_role,
    )
    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=user_role)
    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=user_role,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
def test_team_spend_by_user_reachable_by_non_admin(user_role):
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=user_role,
    )
    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=user_role)
    request = MagicMock(spec=Request)
    request.query_params = {}

    def outcome(route: str) -> str:
        try:
            RouteChecks.non_proxy_admin_allowed_routes_check(
                user_obj=user_obj,
                _user_role=user_role,
                route=route,
                request=request,
                valid_token=valid_token,
                request_data={},
            )
        except Exception as exc:
            return f"denied: {exc}"
        return "allowed"

    assert outcome("/team/spend/by_user") == "allowed"
    assert outcome("/team/spend/by_key").startswith("denied: Authentication Error, Only proxy admin")


def test_user_daily_activity_aggregated_not_covered_by_prefix_match():
    """check_route_access is exact-match plus explicit wildcards, so listing the
    parent /user/daily/activity does not implicitly cover the /aggregated
    sub-path. Pins the reason the sibling needs its own entry.
    """
    assert not RouteChecks.check_route_access(
        route="/user/daily/activity/aggregated",
        allowed_routes=["/user/daily/activity"],
    )


@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
def test_organization_daily_activity_reachable_by_non_admin_roles(user_role):
    """The Organization Usage dashboard calls /organization/daily/activity, whose
    handler restricts results to organizations the caller is ORG_ADMIN of (and
    403s on any other org). That scoping is unreachable unless the route layer
    lets a non-proxy-admin through first: the route belongs to no info /
    management / org_admin_only list, so self_managed_routes is the only entry
    granting it, and dropping it 401s every org admin's Organization Usage view
    before the handler ever runs.
    """
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=user_role,
    )
    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=user_role)
    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=user_role,
        route="/organization/daily/activity",
        request=request,
        valid_token=valid_token,
        request_data={},
    )


def test_organization_daily_activity_not_granted_by_org_admin_request_data_branch():
    """The org-admin branch of the route gate cannot grant this route, so the
    self_managed_routes entry is load-bearing rather than redundant.

    Query params do reach request_data, so the reason is not body-vs-query: it
    is the key name. user_is_org_admin reads ``organization_id`` (singular) and
    ``organizations``, while this endpoint's filter is ``organization_ids``
    (plural), and the dashboard's first page load sends no organization filter
    at all. Both shapes are pinned below because renaming the query param would
    otherwise silently change which gate is doing the work.
    """
    user_obj = LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        organization_memberships=[
            LiteLLM_OrganizationMembershipTable(
                user_id="test_user",
                organization_id="org-a",
                user_role=LitellmUserRoles.ORG_ADMIN.value,
                created_at=datetime.now(),
                updated_at=datetime.now(),
            )
        ],
    )

    # The dashboard's default page load: no organization filter at all.
    assert not user_is_org_admin(request_data={}, user_object=user_obj)
    # The filtered load, naming an org this user really does administer.
    assert not user_is_org_admin(request_data={"organization_ids": "org-a"}, user_object=user_obj)
    # The key name the helper would have had to see to grant it.
    assert user_is_org_admin(request_data={"organization_id": "org-a"}, user_object=user_obj)
    assert not RouteChecks.check_route_access(
        route="/organization/daily/activity",
        allowed_routes=LiteLLMRoutes.org_admin_only_routes.value,
    )


@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
        LitellmUserRoles.TEAM.value,
    ],
)
@pytest.mark.parametrize(
    "dry_run_route",
    ["/auto_router/test_routing", "/auto_router/validate_complexity_router_config"],
)
def test_auto_router_dry_runs_share_model_new_audience(user_role, dry_run_route):
    """The dry runs serve whoever can draft a save on /model/new, no one else: a role
    must get the same allow-or-403 from both layers' route check, or the form's
    pre-save call 403s for an operator whose save would have been accepted."""

    def outcome(route: str) -> str:
        user_obj = LiteLLM_UserTable(
            user_id="test_user",
            user_email="test@example.com",
            user_role=user_role,
        )
        valid_token = UserAPIKeyAuth(
            user_id="test_user",
            user_role=user_role,
        )
        request = MagicMock(spec=Request)
        request.query_params = {}
        try:
            RouteChecks.non_proxy_admin_allowed_routes_check(
                user_obj=user_obj,
                _user_role=user_role,
                route=route,
                request=request,
                valid_token=valid_token,
                request_data={},
            )
            return "allowed"
        except HTTPException:
            return "rejected"

    assert outcome(dry_run_route) == outcome("/model/new")
    # Anchor so parity cannot be satisfied by both routes 403ing for everyone
    if user_role == LitellmUserRoles.INTERNAL_USER.value:
        assert outcome(dry_run_route) == "allowed"


AGENT_MANAGEMENT_ROUTES = [
    "/v1/agents",
    "/v1/agents/abc-123",
    "/v1/agents/make_public",
    "/v1/agents/abc-123/make_public",
    "/v1/agents/abc-123/kill_switch",
]

AGENT_INFERENCE_ROUTES = [
    "/a2a/abc-123",
    "/a2a/abc-123/message/send",
    "/a2a/abc-123/message/stream",
    "/v1/a2a/abc-123/message/stream",
    "/a2a/abc-123/.well-known/agent-card.json",
]


@pytest.mark.parametrize("route", AGENT_MANAGEMENT_ROUTES)
def test_agent_management_routes_classified_as_management_not_llm_api(route):
    """Agent registry CRUD must be management routes, not llm_api routes.

    Regression for the Admin UI Agents tab failing with "LLM API routes are
    disabled for this instance." on admin nodes that set
    DISABLE_LLM_API_ENDPOINTS.
    """

    assert RouteChecks.is_llm_api_route(route=route) is False
    assert RouteChecks.is_management_route(route=route) is True


@pytest.mark.parametrize("route", AGENT_INFERENCE_ROUTES)
def test_agent_inference_routes_stay_llm_api(route):
    """A2A invocation stays on the data plane, gated by DISABLE_LLM_API_ENDPOINTS."""

    assert RouteChecks.is_llm_api_route(route=route) is True
    assert RouteChecks.is_management_route(route=route) is False


@pytest.mark.parametrize("route", AGENT_MANAGEMENT_ROUTES + AGENT_INFERENCE_ROUTES)
def test_agent_routes_union_still_covers_both_halves(route):
    """Keys configured with allowed_routes=["agent_routes"] must keep both halves."""

    assert RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.agent_routes.value) is True


@pytest.mark.parametrize("route", AGENT_MANAGEMENT_ROUTES)
@pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
def test_virtual_key_llm_api_routes_allows_agent_registry(route, method):
    """Keys with allowed_routes=["llm_api_routes"] could reach agent CRUD before the
    inference/management split and must still reach it after.

    Writes remain proxy-admin-only inside agent_endpoints/endpoints.py, so this
    carve-out is not method-aware.
    """

    valid_token = UserAPIKeyAuth(user_id="test_user", allowed_routes=["llm_api_routes"])

    assert (
        RouteChecks.is_virtual_key_allowed_to_call_route(
            route=route,
            valid_token=valid_token,
            request=_mock_request(method),
        )
        is True
    )


@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
        None,
    ],
)
@pytest.mark.parametrize("method, route", [("GET", "/v1/agents"), ("POST", "/v1/agents")])
def test_agent_registry_route_gate_open_to_non_admin_roles(user_role, method, route):
    """Non-admin callers reached agent CRUD through llm_api_routes before the split.

    The route gate must keep letting them through so the handlers can scope the
    listing by role and 403 non-admin writes themselves.
    """

    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=user_role)
    request = MagicMock(spec=Request)
    request.method = method
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=LiteLLM_UserTable(user_id="test_user", user_role=user_role),
        _user_role=user_role,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


def test_proxy_admin_viewer_user_update_password_param_rejected():
    """The self-service /user/update password carve-out is closed: non-admins
    change their own password through /user/password/change, which verifies
    the current password. Admin password sets don't pass through this check."""
    with pytest.raises(HTTPException) as exc_info:
        RouteChecks._check_proxy_admin_viewer_access(
            route="/user/update",
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            request_data={"password": "hunter2hunter2"},
        )
    assert exc_info.value.status_code == 403
    assert "password" in str(exc_info.value.detail)


def test_proxy_admin_viewer_user_update_user_email_still_allowed():
    request = MagicMock(spec=Request)
    request.method = "POST"

    allowed = RouteChecks._check_proxy_admin_viewer_access(
        route="/user/update",
        _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
        request_data={"user_email": "viewer@example.com"},
        request=request,
    )

    assert allowed is None


def test_proxy_admin_viewer_can_change_own_password():
    request = MagicMock(spec=Request)
    request.method = "POST"

    allowed = RouteChecks._check_proxy_admin_viewer_access(
        route="/user/password/change",
        _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
        request_data={"current_password": "a", "new_password": "b"},
        request=request,
    )

    assert allowed is None


@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
    ],
)
def test_non_admin_roles_can_change_own_password(user_role):
    valid_token = UserAPIKeyAuth(user_id="test_user", user_role=user_role)
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.query_params = {}

    allowed = RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=LiteLLM_UserTable(user_id="test_user", user_role=user_role),
        _user_role=user_role,
        route="/user/password/change",
        request=request,
        valid_token=valid_token,
        request_data={"current_password": "a", "new_password": "b"},
    )

    assert allowed is None


def _password_reset_session_token() -> UserAPIKeyAuth:
    """The UI session key `authenticate_user` mints for a user flagged
    `password_reset_required`."""
    return UserAPIKeyAuth(
        user_id="flagged_user",
        allowed_routes=list(PASSWORD_RESET_ALLOWED_ROUTES),
        metadata={"password_reset_required": True},
    )


@pytest.mark.parametrize("route", ["/user/password/change", "/management/v1/users/me"])
def test_password_reset_session_can_reach_change_password_and_its_own_identity(route):
    result = RouteChecks.is_virtual_key_allowed_to_call_route(
        route=route,
        valid_token=_password_reset_session_token(),
    )

    assert result is True


@pytest.mark.parametrize(
    "role",
    [LitellmUserRoles.INTERNAL_USER.value, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value],
)
def test_non_admin_user_can_read_its_own_identity(role):
    allowed = RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=LiteLLM_UserTable(user_id="test_user", user_role=role),
        _user_role=role,
        route="/management/v1/users/me",
        request=MagicMock(spec=Request, query_params={}),
        valid_token=UserAPIKeyAuth(user_id="test_user", user_role=role),
        request_data={},
    )

    assert allowed is None


@pytest.mark.parametrize(
    "route",
    [
        "/user/info",
        "/key/generate",
        "/user/update",
        "/chat/completions",
    ],
)
def test_password_reset_session_is_blocked_everywhere_else_with_reset_message(route):
    """Server-side enforcement of the forced reset: a script that logs in via
    /v2/login and drives the management API with the session key must get a 403
    naming the remediation endpoint, on every route but the change-password one."""
    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.is_virtual_key_allowed_to_call_route(
            route=route,
            valid_token=_password_reset_session_token(),
        )

    assert exc_info.value.status_code == 403
    assert "password must be changed" in str(exc_info.value.detail)
    assert "/user/password/change" in str(exc_info.value.detail)


def test_restricted_key_without_reset_marker_keeps_generic_message():
    """The reset-specific 403 must not leak onto ordinary allowed_routes keys."""
    valid_token = UserAPIKeyAuth(
        user_id="test_user",
        allowed_routes=["/chat/completions"],
    )

    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.is_virtual_key_allowed_to_call_route(
            route="/user/info",
            valid_token=valid_token,
        )

    assert exc_info.value.status_code == 403
    assert "password must be changed" not in str(exc_info.value.detail)
    assert "not allowed to call this route" in str(exc_info.value.detail)


TEAM_CALLBACK_ROUTES = (
    "/team/06bda574-5ca9-43d3-beb8-3b23c2f17112/callback",
    "/team/06bda574-5ca9-43d3-beb8-3b23c2f17112/callback/langfuse",
    # the routes register team_id with the :path converter, so a team id may
    # contain a slash
    "/team/tenant/06bda574/callback",
    "/team/tenant/06bda574/callback/langfuse",
    # team_id is a free-form string, so it may also contain a colon
    "/team/tenant:06bda574/callback",
    "/team/tenant:06bda574/callback/langfuse",
    # or both, which is the shape neither a "[^:]+" nor a "[^/]+" expansion
    # of the placeholder reaches on its own
    "/team/tenant:acme/prod/callback",
    "/team/tenant:acme/prod/callback/langfuse",
)


def _gate(route, role) -> str:
    """Drive the real route gate for a non-proxy-admin caller.

    Reports "allowed" when the gate lets the request through to its handler, and
    the denial message otherwise, so a caller asserts the verdict as a value
    instead of on whether an exception escaped.
    """
    user_obj = LiteLLM_UserTable(
        user_id="team_admin_user",
        user_email="team-admin@example.com",
        user_role=role,
    )
    request = MagicMock(spec=Request)
    request.query_params = {}
    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=role,
            route=route,
            request=request,
            valid_token=UserAPIKeyAuth(user_id="team_admin_user", user_role=role),
            request_data={},
        )
    except Exception as exc:
        return f"denied: {exc}"
    return "allowed"


def test_team_callback_routes_are_self_managed():
    """The grant has to come from self_managed_routes specifically.

    That list is the one whose entries carry no role predicate, so the handler
    decides. Granting the same paths through internal_user_routes instead would
    look identical for an internal_user while silently denying the org admins and
    view-only roles that list does not cover.
    """
    for template in (
        "/team/{team_id:path}/callback",
        "/team/{team_id:path}/callback/{callback_name}",
    ):
        assert template in LiteLLMRoutes.self_managed_routes.value


@pytest.mark.parametrize("route", TEAM_CALLBACK_ROUTES)
@pytest.mark.parametrize(
    "role",
    [
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
        LitellmUserRoles.ORG_ADMIN.value,
    ],
)
def test_team_callback_routes_reach_their_handler_for_non_admins(route, role):
    """A team admin manages their own team's logging callbacks, so the route gate
    must let a non-proxy-admin through to the handler.

    The handler is what authorizes: every team callback endpoint asks
    TeamAccess.allows, which admits only a proxy admin, an org admin for the
    team, or an admin of that team, and 403s everyone else. Before this, the gate
    rejected the team admin with a 401 naming proxy admin, so the handler's own
    check was unreachable for them.
    """
    assert _gate(route, role) == "allowed"


@pytest.mark.parametrize(
    "pattern, route, matches",
    [
        # a :path placeholder takes what the router's path converter takes
        ("/team/{team_id:path}/callback", "/team/plain/callback", True),
        ("/team/{team_id:path}/callback", "/team/tenant/acme/callback", True),
        ("/team/{team_id:path}/callback", "/team/tenant:acme/callback", True),
        ("/team/{team_id:path}/callback", "/team/tenant:acme/prod/callback", True),
        # and still has to reach the template's own suffix
        ("/team/{team_id:path}/callback", "/team/tenant:acme/disable_logging", False),
        # a template with a ":" literal after the placeholder keeps the suffix
        (
            "/v1beta/models/{model_name:path}:generateContent",
            "/v1beta/models/gemini-2.5-flash:generateContent",
            True,
        ),
        (
            "/v1beta/models/{model_name:path}:generateContent",
            "/v1beta/models/publishers/google/gemini-2.5-flash:generateContent",
            True,
        ),
        ("/v1beta/models/{model_name:path}:generateContent", "/v1beta/models/:generateContent", True),
        ("/models/{model_name:path}:streamGenerateContent", "/models/:streamGenerateContent", True),
        ("/v1beta/models/{model_name:path}:generateContent", "/v1beta/models/:countTokens", False),
        ("/v1beta/models/{model_name:path}:generateContent", "/v1beta/models/a:b:generateContent", True),
        ("/v1beta/models/{model_name:path}:countTokens", "/v1beta/models/a:generateContent:countTokens", True),
        ("/v1beta/models/{model_name:path}:generateContent", "/v1beta/models/a:generateContent:countTokens", False),
        # the route still has to end in the template's own verb
        (
            "/v1beta/models/{model_name:path}:generateContent",
            "/v1beta/models/gemini-2.5-flash:countTokens",
            False,
        ),
        # a %0A in the value reaches the handler through the path converter, so
        # the gate has to see it too or DISABLE_ADMIN_ENDPOINTS is bypassable
        ("/v1/mcp/server/{path:path}", "/v1/mcp/server/abc\ndef", True),
        ("/team/{team_id:path}/callback", "/team/ten\nant/callback", True),
        ("/v1beta/models/{model_name:path}:generateContent", "/v1beta/models/gem\nini:generateContent", True),
        # an ordinary placeholder stays one segment
        ("/team/{team_id}/members/me", "/team/abc/members/me", True),
        ("/team/{team_id}/members/me", "/team/tenant/abc/members/me", False),
        ("/team/{team_id}/members/me", "/team/ab\nc/members/me", True),
    ],
)
def test_path_placeholder_matches_what_the_router_accepts(pattern, route, matches):
    """The gate's placeholder expansion has to agree with the router's.

    A team id may carry a slash, a colon, or both, and the router mounted these
    paths with the same :path converter, so an id the router routes must not be
    an id the gate fails to recognize. A template whose own suffix begins with a
    colon still has to end in that suffix, so ":generateContent" never matches a
    ":countTokens" request.
    """
    assert RouteChecks._route_matches_pattern(route=route, pattern=pattern) is matches


GOOGLE_MODEL_PATH_TEMPLATES: Final = tuple(
    route for route in LiteLLMRoutes.google_routes.value if "{model_name:path}" in route
)


@pytest.mark.parametrize(
    "route, unbilled",
    [
        ("/v1beta/models/gemini-text:countTokens", True),
        ("/v1beta/models/gemini-text:v1:countTokens", True),
        ("/models/a:generateContent:countTokens", True),
        ("/v1beta/models/:countTokens", True),
        ("/v1/messages/count_tokens", True),
        ("/v1beta/models/gemini-text:v1:generateContent", False),
        ("/v1beta/models/countTokens:generateContent", False),
        ("/v1beta/models/a:countTokens:generateContent", False),
    ],
)
def test_count_tokens_is_unbilled_whatever_colons_the_model_name_holds(route: str, unbilled: bool) -> None:
    assert RouteChecks.is_unbilled_route(route) is unbilled


@pytest.mark.parametrize("template", GOOGLE_MODEL_PATH_TEMPLATES)
@pytest.mark.parametrize("model_name", ["", "gemini-text", "publishers/google/gemini-2.5-flash", "a:b"])
def test_google_model_route_gate_agrees_with_the_router(template: str, model_name: str) -> None:
    route: Final = template.replace("{model_name:path}", model_name)
    router_regex, _, _ = compile_path(template)

    assert router_regex.match(route) is not None
    assert RouteChecks._route_matches_pattern(route=route, pattern=template) is True
    assert RouteChecks.is_llm_api_route(route=route) is True


# Every other route the proxy mounts under /team/{team_id}, spelled the way it
# is registered. None of them takes a path converter, so none can be reached by
# a URL that ends in the callback suffix.
PROTECTED_TEAM_ROUTES = (
    "/team/06bda574-5ca9-43d3-beb8-3b23c2f17112",
    "/team/06bda574-5ca9-43d3-beb8-3b23c2f17112/disable_logging",
    "/team/06bda574-5ca9-43d3-beb8-3b23c2f17112/members/me",
    "/team/06bda574-5ca9-43d3-beb8-3b23c2f17112/member/u-1/reset_spend",
    # the same routes with the callback suffix spliced in, which is the shape a
    # caller would craft to make a protected route look self-managed
    "/team/06bda574/callback/disable_logging/x",
    "/team/06bda574/callback/member/u-1/reset_spend",
    "/team/06bda574/callback/members/me",
)


@pytest.mark.parametrize("route", PROTECTED_TEAM_ROUTES)
def test_the_callback_grant_does_not_reach_another_team_route(route):
    """Widening the callback templates must not hand out any neighbouring route.

    The grant is two templates ending in the callback suffix. Every other team
    route registers an ordinary single-segment placeholder, so no URL the router
    sends to one of them can end in "/callback" or "/callback/<name>" -- and the
    gate must agree, or a crafted team id would carry a caller into a handler
    the grant never covered.
    """
    for template in (
        "/team/{team_id:path}/callback",
        "/team/{team_id:path}/callback/{callback_name}",
    ):
        assert RouteChecks._route_matches_pattern(route=route, pattern=template) is False


def test_team_disable_logging_stays_proxy_admin_only():
    """disable_logging was left out of the grant, so it must still be rejected at
    the gate. It is the one team callback route a team admin cannot reach."""
    verdict = _gate(
        "/team/06bda574-5ca9-43d3-beb8-3b23c2f17112/disable_logging",
        LitellmUserRoles.INTERNAL_USER.value,
    )

    assert "Only proxy admin" in verdict
    assert "disable_logging" in verdict


@pytest.mark.parametrize(
    "route",
    [
        "/team/06bda574-5ca9-43d3-beb8-3b23c2f17112",
        "/team/06bda574-5ca9-43d3-beb8-3b23c2f17112/model/add",
    ],
)
def test_neighbouring_team_routes_stay_closed(route):
    """The grant is the callback paths and nothing else on the team namespace."""
    assert "Only proxy admin" in _gate(route, LitellmUserRoles.INTERNAL_USER.value)


@pytest.mark.parametrize(
    "route",
    [
        "/claude-code/marketplace.json",
        "/claude-code/plugins",
        "/claude-code/plugins/my-skill",
    ],
)
def test_claude_code_marketplace_routes_open_to_internal_users(route):
    """Per-skill visibility is enforced inside the handler, so the route gate must let non-admins through."""
    assert RouteChecks.is_llm_api_route(route) is True
    assert _gate(route, LitellmUserRoles.INTERNAL_USER.value) == "allowed"


@pytest.mark.parametrize(
    "user_role", [None, LitellmUserRoles.INTERNAL_USER.value, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value]
)
@pytest.mark.parametrize("allowed_routes", [None, ["llm_api_routes"]])
def test_auto_router_session_is_reachable_by_any_key_but_benchmarks_stays_admin_only(
    user_role: str | None, allowed_routes: list[str] | None
) -> None:
    valid_token: Final = UserAPIKeyAuth(api_key="hash-of-caller", user_role=user_role, allowed_routes=allowed_routes)
    request: Final = Request({"type": "http", "method": "GET", "query_string": b"session_id=sess-1"})

    assert RouteChecks.should_call_route("/auto_router/session", valid_token, request) is True
    assert RouteChecks.is_llm_api_route("/auto_router/session") is False

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=None,
        _user_role=user_role,
        route="/auto_router/session",
        request=request,
        valid_token=valid_token,
        request_data={},
    )
    with pytest.raises(Exception, match="Only proxy admin"):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=user_role,
            route="/auto_router/benchmarks",
            request=request,
            valid_token=valid_token,
            request_data={},
        )


@pytest.mark.parametrize(
    "route,method,allowed_routes",
    [
        ("/auto_router/session", method, ["llm_api_routes"])
        for method in ("POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", None)
    ]
    + [
        (route, "GET", ["llm_api_routes"])
        for route in (
            "/auto_router/benchmarks",
            "/auto_router/test_routing",
            "/auto_router/validate_complexity_router_config",
            "/auto_router/session/other",
            "/auto_router/sessions",
        )
    ]
    + [
        ("/auto_router/session", "GET", allowed_routes)
        for allowed_routes in (["/v1/messages"], ["info_routes"], ["openai_routes"])
    ],
)
def test_auto_router_session_read_grant_rejects_other_methods_paths_and_scopes(
    route: str, method: str | None, allowed_routes: list[str]
) -> None:
    valid_token: Final = UserAPIKeyAuth(api_key="hash-of-caller", allowed_routes=allowed_routes)
    request: Final = Request({"type": "http", "method": method}) if method is not None else None

    with pytest.raises(HTTPException) as error:
        RouteChecks.should_call_route(route, valid_token, request)

    assert error.value.status_code == 403


@pytest.mark.parametrize("route", ["/key/generate", "/key/update", "/key/delete"])
def test_team_service_account_key_allowed_key_management_routes(route):
    """A service account key (user_id=None, team_id set, metadata.service_account_id)
    can reach key-management routes; team scoping is enforced in the handlers."""
    valid_token = UserAPIKeyAuth(
        api_key="sk",
        team_id="t1",
        user_id=None,
        metadata={"service_account_id": "ci"},
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    result = RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=None,
        _user_role=None,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )
    assert result is None


@pytest.mark.parametrize("route", ["/team/new", "/spend/logs/ui", "/key/regenerate"])
def test_team_service_account_key_rejected_outside_generate_update_and_delete(route):
    """The service account carve-out covers only /key/generate, /key/update, and /key/delete; other
    key-management routes lack team scoping for a userless caller and stay denied."""
    valid_token = UserAPIKeyAuth(
        api_key="sk",
        team_id="t1",
        user_id=None,
        metadata={"service_account_id": "ci"},
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update"):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=None,
            route=route,
            request=request,
            valid_token=valid_token,
            request_data={},
        )


def test_team_key_without_service_account_marker_still_rejected():
    """A team key without metadata.service_account_id is not a service account
    and still cannot reach key-management routes."""
    valid_token = UserAPIKeyAuth(
        api_key="sk",
        team_id="t1",
        user_id=None,
        metadata={},
    )
    request = MagicMock(spec=Request)
    request.query_params = {}

    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update"):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=None,
            route="/key/generate",
            request=request,
            valid_token=valid_token,
            request_data={},
        )


@pytest.mark.parametrize("route", ["/project/new", "/project/update"])
def test_project_write_routes_reach_endpoint_for_internal_user(route):
    """The route gate lets a non-admin through so /project/new and /project/update can apply the
    team_admin_editable_team_fields projects permission themselves, instead of a blanket 401."""
    valid_token = UserAPIKeyAuth(user_id="team_admin", user_role=LitellmUserRoles.INTERNAL_USER.value)
    request = MagicMock(spec=Request)
    request.query_params = {}

    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=None,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route=route,
        request=request,
        valid_token=valid_token,
        request_data={},
    )


def test_project_delete_route_stays_proxy_admin_only():
    valid_token = UserAPIKeyAuth(user_id="team_admin", user_role=LitellmUserRoles.INTERNAL_USER.value)
    request = MagicMock(spec=Request)
    request.query_params = {}

    with pytest.raises(Exception, match="Only proxy admin can be used to generate, delete, update"):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/project/delete",
            request=request,
            valid_token=valid_token,
            request_data={},
        )


@pytest.mark.parametrize("route", ("/mcp/sse", "/mcp/sse/", "/mcp/sse/messages", "/mcp/sse/messages/"))
@pytest.mark.parametrize("route_group", ("mcp_routes", "llm_api_routes", "openai_routes"))
def test_legacy_sse_respects_virtual_key_route_permissions(route: str, route_group: str) -> None:
    token: Final = UserAPIKeyAuth(
        user_id="sse-caller", user_role=LitellmUserRoles.INTERNAL_USER, allowed_routes=[route_group]
    )
    request: Final = Request({"type": "http", "method": "POST" if "messages" in route else "GET", "path": route})
    if route_group == "openai_routes":
        with pytest.raises(HTTPException) as caught:
            RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=token, request=request)
        assert caught.value.status_code == 403
        return
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=None,
        _user_role=LitellmUserRoles.INTERNAL_USER,
        route=route,
        request=request,
        valid_token=token,
        request_data={},
    )
    assert RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=token, request=request)


@pytest.mark.parametrize(
    "route",
    (
        "/v1/traces",
        "/v1/traces/trace-id",
        "/v1/traces/trace-id/conversation",
        "/v1/traces/trace-id/spans/span-id",
        "/v1/traces/trace-id/spans/span-id/error",
    ),
)
def test_non_admin_trace_reads_reach_endpoint_visibility_checks(route: str) -> None:
    user_role: Final = LitellmUserRoles.INTERNAL_USER
    user: Final = LiteLLM_UserTable(user_id="reader", user_role=user_role.value)
    auth: Final = UserAPIKeyAuth(user_id="reader", user_role=user_role)
    request: Final = Request({"type": "http", "method": "GET", "query_string": b""})
    assert RouteChecks.is_llm_api_route(route)
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user, _user_role=user_role.value, route=route, request=request, valid_token=auth, request_data={}
    )


_DOT_SEGMENT_PAST_THE_DECODING_LIMIT: Final = ("%" + "25" * 70 + "2e") * 2
_LONG_SEGMENT: Final = "a" * 20000

_DENY_TEST_REGISTERED_ROUTES: Final = {
    "test-uuid-1:subpath:/svc:GET,POST": {
        "endpoint_id": "test-uuid-1",
        "path": "/svc",
        "type": "subpath",
        "auth": True,
    },
}


def _check_route_with_registered_routes(
    route: str, valid_token: UserAPIKeyAuth, user_role: LitellmUserRoles = LitellmUserRoles.INTERNAL_USER
) -> None:
    request: Final = MagicMock(spec=Request)
    request.method = "POST"
    with (
        pytest.MonkeyPatch.context() as env,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            _DENY_TEST_REGISTERED_ROUTES,
        ),
    ):
        env.delenv("SERVER_ROOT_PATH", raising=False)
        _is_api_route_allowed(
            route=route,
            request=request,
            request_data={},
            valid_token=valid_token,
            user_obj=LiteLLM_UserTable(user_id="test_user", user_role=user_role.value),
        )


@pytest.mark.parametrize(
    "metadata, team_metadata, denied_route",
    [
        ({"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/admin"]}, {}, "/svc/admin"),
        ({"denied_passthrough_routes": ["/svc/admin"]}, {"allowed_passthrough_routes": ["/svc"]}, "/svc/admin"),
        ({"allowed_passthrough_routes": ["/svc"]}, {"denied_passthrough_routes": ["/svc/admin"]}, "/svc/admin"),
        ({"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/adm*"]}, {}, "/svc/adm*"),
    ],
    ids=["key-deny-beats-key-allow", "key-deny-beats-team-allow", "team-deny-beats-key-allow", "wildcard-deny"],
)
def test_denied_passthrough_routes_win_over_allow(
    metadata: dict[str, list[str]], team_metadata: dict[str, list[str]], denied_route: str
) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata=metadata,
        team_metadata=team_metadata,
    )

    with pytest.raises(HTTPException) as exc_info:
        _check_route_with_registered_routes(route="/svc/admin/users", valid_token=valid_token)

    assert exc_info.value.status_code == 403
    assert f"Matched `{denied_route}` in `denied_passthrough_routes`" in exc_info.value.detail


@pytest.mark.parametrize(
    "denied",
    [
        pytest.param(["/other", None], id="null_entry"),
        pytest.param("/other", id="bare_string"),
        pytest.param(5, id="number"),
    ],
)
def test_a_malformed_deny_list_denies_every_route_instead_of_failing(denied: object) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": ["/svc"]},
        team_metadata={"denied_passthrough_routes": denied},
    )

    with pytest.raises(HTTPException) as exc_info:
        _check_route_with_registered_routes(route="/svc/public", valid_token=valid_token)

    assert exc_info.value.status_code == 403
    assert "Matched `(not a list of routes)` in `denied_passthrough_routes`" in exc_info.value.detail


@pytest.mark.parametrize(
    "denied",
    [
        pytest.param([], id="empty_list"),
        pytest.param("", id="empty_string"),
        pytest.param(0, id="zero"),
        pytest.param(False, id="false"),
        pytest.param({}, id="empty_dict"),
    ],
)
def test_an_empty_deny_list_denies_nothing(denied: object) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": ["/svc"]},
        team_metadata={"denied_passthrough_routes": denied},
    )

    assert (
        RouteChecks.matching_denied_passthrough_route(
            route="/svc/public", metadata_sources=(valid_token.metadata, valid_token.team_metadata)
        )
        is None
    )
    _check_route_with_registered_routes(route="/svc/public", valid_token=valid_token)


@pytest.mark.parametrize(
    ("team_allowed_routes", "expected"),
    [(["/openai/*"], True), (["/openai/*", None], False), ("/openai/*", False)],
    ids=["list", "null_entry", "bare_string"],
)
def test_jwt_team_routes_grant_only_from_a_list_of_routes(team_allowed_routes: object, expected: bool) -> None:
    assert (
        RouteChecks.jwt_team_routes_grant_pass_through(
            route="/openai/x",
            team_allowed_routes=team_allowed_routes,  # pyright: ignore[reportArgumentType]  # malformed on purpose
        )
        is expected
    )


@pytest.mark.parametrize(
    "route",
    ["/svc/public", "/svc/administrator", "/anthropic/v1/messages", "/chat/completions"],
    ids=["allowed-sibling", "no-false-prefix-match", "built-in-provider-route", "llm-api-route"],
)
def test_denied_passthrough_routes_leave_other_routes_untouched(route: str) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={
            "allowed_passthrough_routes": ["/svc"],
            "denied_passthrough_routes": ["/svc/admin", "/anthropic", "/chat/completions"],
        },
    )

    _check_route_with_registered_routes(route=route, valid_token=valid_token)


@pytest.mark.parametrize(
    ("route", "metadata"),
    [
        pytest.param(
            "/fal_ai/fal-ai/flux/schnell/../../flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai/fal-ai/flux/schnell"]},
            id="fal-ai-grant",
        ),
        pytest.param(
            "/fal_ai/fal-ai/flux/schnell/%2e%2e/%2e%2e/flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai/fal-ai/flux/schnell"]},
            id="fal-ai-grant-encoded-dot-segments",
        ),
        pytest.param(
            "/fal_ai/fal-ai/flux/schnell%2F..%2F..%2Fflux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai/fal-ai/flux/schnell"]},
            id="fal-ai-grant-encoded-slashes",
        ),
        pytest.param(
            "/fal_ai/fal-ai/flux/schnell/%252e%252e/%252e%252e/flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai/fal-ai/flux/schnell"]},
            id="fal-ai-grant-twice-encoded-dot-segments",
        ),
        pytest.param(
            "/watsonx/../ml/v1/text/generation",
            {"allowed_passthrough_routes": ["/watsonx/ml"]},
            id="watsonx-grant-leading-dot-segments",
        ),
        pytest.param(
            "/watsonx/ml/../../ml/v1/text/generation",
            {"allowed_passthrough_routes": ["/watsonx/ml"]},
            id="watsonx-grant-dot-segments-past-the-prefix",
        ),
        pytest.param(
            "/watsonx/%2e%2e/ml/v1/text/generation",
            {"allowed_passthrough_routes": ["/watsonx/ml"]},
            id="watsonx-grant-leading-encoded-dot-segments",
        ),
        pytest.param(
            "/fal_ai/../fal-ai/flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai"], "denied_passthrough_routes": ["/fal_ai/fal-ai/flux-pro"]},
            id="fal-ai-deny-leading-dot-segments",
        ),
        pytest.param(
            "/fal_ai//fal-ai/flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai"], "denied_passthrough_routes": ["/fal_ai/fal-ai/flux-pro"]},
            id="fal-ai-deny-repeated-leading-slash",
        ),
        pytest.param(
            "/fal_ai/fal-ai/x/%2e%2e/flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai"], "denied_passthrough_routes": ["/fal_ai/fal-ai/flux-pro"]},
            id="fal-ai-deny-encoded-dot-segments",
        ),
        pytest.param(
            "/fal_ai/fal-ai/x/../flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai"], "denied_passthrough_routes": ["/fal_ai/fal-ai/flux-pro"]},
            id="fal-ai-deny",
        ),
        pytest.param(
            "/fal_ai/fal-ai//./flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai"], "denied_passthrough_routes": ["/fal_ai/fal-ai/flux-pro"]},
            id="fal-ai-deny-empty-and-single-dot-segments",
        ),
        pytest.param(
            "/langfuse/api/public/ingestion/../traces",
            {"allowed_passthrough_routes": ["/langfuse/api/public/ingestion"]},
            id="langfuse-grant",
        ),
        pytest.param(
            "/watsonx/ml/v1/text/../deployments",
            {"allowed_passthrough_routes": ["/watsonx"], "denied_passthrough_routes": ["/watsonx/ml/v1/deployments"]},
            id="watsonx-deny",
        ),
        pytest.param(
            "/svc/public/../admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant",
        ),
        pytest.param(
            "/svc/public/%2e%2e/admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-encoded-dot-segments",
        ),
        pytest.param(
            "/svc/public/%2E%2E/admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-uppercase-encoded-dot-segments",
        ),
        pytest.param(
            "/svc/public/.%2e/admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-mixed-encoded-dot-segments",
        ),
        pytest.param(
            "/svc/public/%252e%252e/admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-twice-encoded-dot-segments",
        ),
        pytest.param(
            "/svc/public%2F..%2Fadmin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-encoded-slashes",
        ),
        pytest.param(
            "/svc/public/%2e%2e/%2e%2e/admin",
            {"allowed_passthrough_routes": ["/svc"]},
            id="registered-endpoint-grant-encoded-dot-segments-past-the-endpoint",
        ),
        pytest.param(
            "/svc/x/%2e%2e/admin/users",
            {"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/admin"]},
            id="registered-endpoint-deny-encoded-dot-segments",
        ),
        pytest.param(
            "/svc/public/%3F/%252e%252e/%252e%252e/admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-encoded-question-mark-before-twice-encoded-dot-segments",
        ),
        pytest.param(
            "/svc/public/%23/%252e%252e/%252e%252e/admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-encoded-hash-before-twice-encoded-dot-segments",
        ),
        pytest.param(
            "/svc/x/%3F/%252e%252e/%252e%252e/admin/users",
            {"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/admin"]},
            id="registered-endpoint-deny-encoded-question-mark-before-twice-encoded-dot-segments",
        ),
        pytest.param(
            "/fal_ai/fal-ai/flux/schnell/%3F/%252e%252e/%252e%252e/%252e%252e/flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai/fal-ai/flux/schnell"]},
            id="fal-ai-grant-encoded-question-mark-before-twice-encoded-dot-segments",
        ),
        pytest.param(
            "/svc/public/%2525252525252525252e%2525252525252525252e/admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-dot-segments-encoded-ten-times",
        ),
        pytest.param(
            "/svc/x/%2525252525252525252e%2525252525252525252e/admin/users",
            {"allowed_passthrough_routes": ["/", "/svc"], "denied_passthrough_routes": ["/svc/admin"]},
            id="registered-endpoint-deny-under-a-root-grant-dot-segments-encoded-ten-times",
        ),
        pytest.param(
            "/fal_ai/fal-ai/x/%2525252525252525252e%2525252525252525252e/flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai"], "denied_passthrough_routes": ["/fal_ai/fal-ai/flux-pro"]},
            id="fal-ai-deny-dot-segments-encoded-ten-times",
        ),
        pytest.param(
            "/svc/x/%2525252525252525252e%2525252525252525252e/admin/users",
            {"allowed_passthrough_routes": [""], "denied_passthrough_routes": ["/svc/admin"]},
            id="registered-endpoint-deny-under-an-empty-grant-dot-segments-encoded-ten-times",
        ),
        pytest.param(
            "/svc/public/%252525252525252525%25252525252525252532e%252525252525252525%25252525252525252532e/admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-nested-escape-dot-segments-encoded-ten-times",
        ),
        pytest.param(
            "/svc/public/%2525252525252525252E%2525252525252525252E/admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-uppercase-dot-segments-encoded-ten-times",
        ),
        pytest.param(
            "/svc/public%2525252525252525252F..%2525252525252525252Fadmin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-slashes-encoded-ten-times",
        ),
        pytest.param(
            f"/svc/public/{_DOT_SEGMENT_PAST_THE_DECODING_LIMIT}/admin/users",
            {"allowed_passthrough_routes": ["/svc/public"]},
            id="registered-endpoint-grant-dot-segments-past-the-decoding-limit",
        ),
        pytest.param(
            f"/svc/x/{_DOT_SEGMENT_PAST_THE_DECODING_LIMIT}/admin/users",
            {"allowed_passthrough_routes": ["/", "/svc"], "denied_passthrough_routes": ["/svc/admin"]},
            id="registered-endpoint-deny-under-a-root-grant-dot-segments-past-the-decoding-limit",
        ),
        pytest.param(
            f"/svc/x/{_DOT_SEGMENT_PAST_THE_DECODING_LIMIT}/admin/users",
            {"allowed_passthrough_routes": [""], "denied_passthrough_routes": ["/svc/admin"]},
            id="registered-endpoint-deny-under-an-empty-grant-dot-segments-past-the-decoding-limit",
        ),
        pytest.param(
            f"/svc/public/{_LONG_SEGMENT}/%25252525252e%25252525252e/%25252525252e%25252525252e/admin",
            {"allowed_passthrough_routes": ["/svc"]},
            id="registered-endpoint-grant-long-path-still-escaped-after-its-affordable-rounds",
        ),
        pytest.param(
            f"/fal_ai/fal-ai/x/{_DOT_SEGMENT_PAST_THE_DECODING_LIMIT}/flux-pro/v1.1",
            {"allowed_passthrough_routes": ["/fal_ai"], "denied_passthrough_routes": ["/fal_ai/fal-ai/flux-pro"]},
            id="fal-ai-deny-dot-segments-past-the-decoding-limit",
        ),
        pytest.param(
            "/svc/admin%3Fx",
            {"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/admin"]},
            id="registered-endpoint-deny-encoded-question-mark-after-the-denied-path",
        ),
        pytest.param(
            "/langfuse/api/public/projects%3Fx",
            {"allowed_passthrough_routes": ["/langfuse"], "denied_passthrough_routes": ["/langfuse/api/public/projects"]},
            id="langfuse-deny-encoded-question-mark-after-the-denied-path",
        ),
        pytest.param(
            "/watsonx/ml/v1/text/generation%3Fx",
            {"allowed_passthrough_routes": ["/watsonx"], "denied_passthrough_routes": ["/watsonx/ml/v1/text/generation"]},
            id="watsonx-deny-encoded-question-mark-after-the-denied-path",
        ),
    ],
)
def test_dot_segments_cannot_leave_a_pass_through_grant_or_skip_a_deny_entry(
    route: str, metadata: dict[str, list[str]]
) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user", user_role=LitellmUserRoles.INTERNAL_USER.value, metadata=metadata
    )

    with pytest.raises(HTTPException) as exc_info:
        _check_route_with_registered_routes(route=route, valid_token=valid_token)

    assert exc_info.value.status_code == 403, exc_info.value.detail


@pytest.mark.parametrize(
    ("route", "allowed_route"),
    [
        ("/fal_ai/fal-ai/x/../flux/schnell", "/fal_ai/fal-ai/flux"),
        ("/svc/admin/../public/items", "/svc/public"),
        ("/svc/public/%2e%2e/public/items", "/svc/public"),
        ("/svc/public/items%2Fv2", "/svc/public"),
        ("/svc/public/%2525252e%2525252e/public/items", "/svc/public"),
        (f"/svc/public/{_LONG_SEGMENT}%20b", "/svc/public"),
        ("/svc/public/items%25252525252525252520x", "/svc/public"),
        ("/svc/public/file%252525252525252525252etxt", "/svc/public"),
        ("/svc/public/%2525252525252525252e%2525252525252525252e/public/items", "/svc/public"),
    ],
    ids=[
        "fal-ai",
        "registered-endpoint",
        "registered-endpoint-encoded-dot-segments",
        "registered-endpoint-encoded-slash",
        "registered-endpoint-dot-segments-encoded-four-times",
        "registered-endpoint-space-encoded-ten-times",
        "registered-endpoint-dot-in-a-name-encoded-eleven-times",
        "registered-endpoint-dot-segments-encoded-ten-times-back-inside-the-grant",
        "registered-endpoint-long-path-with-one-escape",
    ],
)
def test_a_dot_segment_route_that_resolves_inside_the_grant_is_allowed(  # test-quality-ok: allowed path returns None, not raising is the observable
    route: str, allowed_route: str
) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": [allowed_route]},
    )

    _check_route_with_registered_routes(route=route, valid_token=valid_token)


@pytest.mark.parametrize(
    ("route", "expected"),
    [("/fal_ai/fal-ai/flux/schnell", True), ("/fal_ai/fal-ai/flux/schnell/../../flux-pro/v1.1", False)],
    ids=["inside-the-grant", "dot-segments-leave-the-grant"],
)
def test_jwt_team_routes_grant_the_route_the_request_is_forwarded_as(route: str, expected: bool) -> None:
    assert (
        RouteChecks.jwt_team_routes_grant_pass_through(route=route, team_allowed_routes=["/fal_ai/fal-ai/flux/*"])
        is expected
    )


@pytest.mark.parametrize(
    ("route", "allowed_route"),
    [("/svc/public/", "/svc/public/"), ("/svc/public/items/", "/svc/public")],
    ids=["grant-with-trailing-slash", "route-with-trailing-slash"],
)
def test_a_trailing_slash_route_keeps_matching_its_pass_through_grant(  # test-quality-ok: allowed path returns None, not raising is the observable
    route: str, allowed_route: str
) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": [allowed_route]},
    )

    _check_route_with_registered_routes(route=route, valid_token=valid_token)


@pytest.mark.parametrize(
    ("route", "team_allowed_route"),
    [("/svc/", "/svc/*"), ("/svc/public/items/", "/svc/public/items/")],
    ids=["wildcard", "exact-path-with-trailing-slash"],
)
def test_jwt_team_routes_grant_a_trailing_slash_route(route: str, team_allowed_route: str) -> None:
    assert RouteChecks.jwt_team_routes_grant_pass_through(route=route, team_allowed_routes=[team_allowed_route])


def test_denied_passthrough_routes_do_not_restrict_proxy_admins() -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
        metadata={"denied_passthrough_routes": ["/svc"]},
        team_metadata={"denied_passthrough_routes": ["/svc"]},
    )

    _check_route_with_registered_routes(
        route="/svc/admin/users", valid_token=valid_token, user_role=LitellmUserRoles.PROXY_ADMIN
    )


@pytest.mark.parametrize(
    "route",
    [
        "/svc/public/../admin/users",
        "/svc/public/../../admin/users",
        "/svc//admin/users",
        "/svc/./admin",
        "/svc/admin?",
        "/svc/admin?/users",
        "/svc/admin#",
        "/svc/admin#/users",
        "/svc/public/../admin?x",
        "/svc/public?x/../admin?",
        "/svc/public#x/../admin#",
    ],
    ids=[
        "dot-dot-segment",
        "dot-dot-past-endpoint-root",
        "empty-segment",
        "dot-segment",
        "query-mark",
        "query-mark-then-subpath",
        "fragment-mark",
        "fragment-mark-then-subpath",
        "dot-dot-then-query-mark",
        "query-mark-then-dot-dot",
        "fragment-mark-then-dot-dot",
    ],
)
def test_dot_and_empty_segments_cannot_reach_a_denied_route(route: str) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/admin"]},
    )

    with pytest.raises(HTTPException) as exc_info:
        _check_route_with_registered_routes(route=route, valid_token=valid_token)

    assert exc_info.value.status_code == 403
    assert "Matched `/svc/admin` in `denied_passthrough_routes`" in exc_info.value.detail


def test_dot_dot_out_of_a_denied_route_is_checked_as_the_route_it_forwards_to() -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/admin"]},
    )

    _check_route_with_registered_routes(route="/svc/admin/../public", valid_token=valid_token)


@pytest.mark.parametrize("denied_route", ["/", "//"])
@pytest.mark.parametrize("route", ["/svc", "/svc/public", "/svc/admin/users"])
def test_root_deny_entry_blocks_every_route(route: str, denied_route: str) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": [denied_route]},
    )

    with pytest.raises(HTTPException) as exc_info:
        _check_route_with_registered_routes(route=route, valid_token=valid_token)

    assert exc_info.value.status_code == 403
    assert f"Matched `{denied_route}` in `denied_passthrough_routes`" in exc_info.value.detail


@pytest.mark.parametrize("route", ["/svc/admin", "/svc/admin/", "/svc/admin/users"])
def test_trailing_slash_deny_entry_blocks_the_route_and_everything_under_it(route: str) -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/admin/"]},
    )

    with pytest.raises(HTTPException) as exc_info:
        _check_route_with_registered_routes(route=route, valid_token=valid_token)

    assert exc_info.value.status_code == 403
    assert "Matched `/svc/admin/` in `denied_passthrough_routes`" in exc_info.value.detail


def test_trailing_slash_deny_entry_does_not_match_a_longer_segment() -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/admin/"]},
    )

    _check_route_with_registered_routes(route="/svc/administrator", valid_token=valid_token)


def test_dot_segments_resolving_outside_a_denied_route_still_pass() -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/admin"]},
    )

    _check_route_with_registered_routes(route="/svc/public/./docs", valid_token=valid_token)


def test_query_text_naming_a_denied_route_still_passes() -> None:
    valid_token: Final = UserAPIKeyAuth(
        user_id="test_user",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        metadata={"allowed_passthrough_routes": ["/svc"], "denied_passthrough_routes": ["/svc/admin"]},
    )

    _check_route_with_registered_routes(route="/svc/public?next=/svc/admin", valid_token=valid_token)


def test_is_llm_api_route():
    assert RouteChecks.is_llm_api_route("/v1/chat/completions") is True
    assert RouteChecks.is_llm_api_route("/v1/completions") is True
    assert RouteChecks.is_llm_api_route("/v1/embeddings") is True
    assert RouteChecks.is_llm_api_route("/v1/images/generations") is True
    assert RouteChecks.is_llm_api_route("/bedrock/model/invoke") is True
    assert RouteChecks.is_llm_api_route("/vertex-ai/text") is True
    assert RouteChecks.is_llm_api_route("/gemini/generate") is True
    assert RouteChecks.is_llm_api_route("/cohere/generate") is True
    assert RouteChecks.is_llm_api_route("/anthropic/messages") is True
    assert RouteChecks.is_llm_api_route("/anthropic/v1/messages") is True
    assert RouteChecks.is_llm_api_route("/azure/endpoint") is True
    assert RouteChecks.is_llm_api_route("/v1/realtime?model=gpt-4o-realtime-preview") is True
    assert RouteChecks.is_llm_api_route("/realtime?model=gpt-4o-realtime-preview") is True
    assert RouteChecks.is_llm_api_route("/openai/deployments/vertex_ai/gemini-1.5-flash/chat/completions") is True
    assert RouteChecks.is_llm_api_route("/openai/deployments/gemini/gemini-1.5-flash/chat/completions") is True
    assert (
        RouteChecks.is_llm_api_route("/openai/deployments/anthropic/claude-sonnet-4-5-20250929/chat/completions")
        is True
    )
    assert RouteChecks.is_llm_api_route("/mcp") is True
    assert RouteChecks.is_llm_api_route("/mcp/") is True
    assert RouteChecks.is_llm_api_route("/mcp/tools") is True
    assert RouteChecks.is_llm_api_route("/mcp/tools/call") is True
    assert RouteChecks.is_llm_api_route("/mcp/tools/list") is True
    assert RouteChecks.is_llm_api_route("/some/random/route") is False
    assert RouteChecks.is_llm_api_route("/key/regenerate/82akk800000000jjsk") is False
    assert RouteChecks.is_llm_api_route("/key/82akk800000000jjsk/delete") is False

    all_llm_api_routes = llm_passthrough_router.routes

    for route in all_llm_api_routes:
        route_path = str(route.path)
        assert RouteChecks.is_llm_api_route(route_path) is True


def test_route_matches_pattern():
    assert RouteChecks._route_matches_pattern("/threads/thread_12345", "/threads/{thread_id}") is True
    assert (
        RouteChecks._route_matches_pattern("/key/regenerate/82akk800000000jjsk", "/key/{token_id}/regenerate") is False
    )
    assert RouteChecks._route_matches_pattern("/v1/chat/completions", "/v1/chat/completions") is True
    assert RouteChecks._route_matches_pattern("/v1/models/gpt-4", "/v1/models/{model_name}") is True
    assert (
        RouteChecks._route_matches_pattern("/v1/chat/completionz/thread_12345", "/v1/chat/completions/{thread_id}")
        is False
    )
    assert RouteChecks._route_matches_pattern("/v1/{thread_id}/messages", "/v1/messages/thread_2345") is False


def _scope_request(method: str, path: str) -> Request:
    return Request({"type": "http", "method": method, "path": path, "query_string": b""})


def _internal_user_check(route: str, method: str, role: LitellmUserRoles = LitellmUserRoles.INTERNAL_USER) -> None:
    user_obj = LiteLLM_UserTable(user_id="u", user_email="u@x", user_role=role.value)
    valid_token = UserAPIKeyAuth(user_id="u", user_role=role)
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=role.value,
        route=route,
        request=_scope_request(method, route),
        valid_token=valid_token,
        request_data={},
    )


@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("GET", "/credentials/user_connections"),
        ("POST", "/credentials/x/user_connection/start"),
        ("POST", "/credentials/x/user_connection/poll"),
        ("POST", "/credentials/x/user_connection/claude_code"),
        ("DELETE", "/credentials/x/user_connection"),
        ("DELETE", "/credentials/a/b/user_connection"),
    ],
)
def test_internal_user_credential_connection_routes_allowed(method: str, route: str) -> None:
    assert _internal_user_check(route, method) is None


@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("PATCH", "/credentials/x/user_connection"),
        ("GET", "/credentials/by_name/x/user_connection"),
        ("PATCH", "/credentials/x/user_connection/start"),
        ("GET", "/credentials/x/user_connection/poll"),
        ("GET", "/credentials/x/user_connection/claude_code"),
        ("DELETE", "/credentials/user_connections"),
        ("PATCH", "/credentials/user_connections"),
    ],
)
def test_internal_user_credential_connection_route_collisions_denied(method: str, route: str) -> None:
    """A name colliding with the connection paths would fall through to the generic
    credential CRUD handlers, so only the exact method/route pairs are allowed."""
    with pytest.raises(Exception, match="Only proxy admin"):
        _internal_user_check(route, method)


@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("GET", "/credentials/user_connections"),
        ("POST", "/credentials/x/user_connection/start"),
        ("POST", "/credentials/x/user_connection/poll"),
        ("POST", "/credentials/x/user_connection/claude_code"),
        ("DELETE", "/credentials/x/user_connection"),
    ],
)
def test_view_only_user_denied_credential_connection_routes(method: str, route: str) -> None:
    with pytest.raises(Exception, match="Only proxy admin"):
        _internal_user_check(route, method, role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)


_SELF_SCOPED_CREDENTIAL_WRITES = (
    ("POST", "/credentials/x/user_connection/start"),
    ("POST", "/credentials/x/user_connection/poll"),
    ("POST", "/credentials/x/user_connection/claude_code"),
    ("DELETE", "/credentials/x/user_connection"),
    ("POST", "/v1/mcp/server/oauth/srv-1/register"),
    ("POST", "/v1/mcp/server/srv-1/oauth-user-credential"),
    ("DELETE", "/v1/mcp/server/srv-1/oauth-user-credential"),
    ("POST", "/v1/mcp/server/srv-1/user-credential"),
    ("DELETE", "/v1/mcp/server/srv-1/user-credential"),
    ("POST", "/v1/mcp/server/srv-1/user-env-vars"),
    ("DELETE", "/v1/mcp/server/srv-1/user-env-vars"),
)


@pytest.mark.parametrize(("method", "route"), _SELF_SCOPED_CREDENTIAL_WRITES)
def test_proxy_admin_viewer_allowed_self_scoped_credential_writes(method: str, route: str) -> None:
    """Regression for LIT-9320: these handlers only write the caller's own credential
    row, so a read-only admin can use them like /user/password/change."""
    assert _internal_user_check(route, method, role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY) is None


@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("POST", "/v1/mcp/server"),
        ("PUT", "/v1/mcp/server"),
        ("DELETE", "/v1/mcp/server/srv-1"),
        ("POST", "/v1/mcp/server/import"),
        ("POST", "/v1/mcp/server/install"),
        ("POST", "/v1/mcp/server/srv-1/pin"),
        ("PATCH", "/v1/mcp/server/srv-1/oauth-user-credential"),
        ("PUT", "/v1/mcp/server/srv-1/user-credential"),
        ("PATCH", "/v1/mcp/server/srv-1/user-env-vars"),
        ("POST", "/v1/mcp/server/srv-1/user-credential/rotate"),
        ("POST", "/v1/mcp/server/oauth/srv-1/token"),
        ("DELETE", "/v1/mcp/server/oauth/srv-1/register"),
        ("PATCH", "/credentials/x/user_connection"),
        ("DELETE", "/credentials/user_connections"),
        ("POST", "/key/generate"),
    ],
)
def test_proxy_admin_viewer_denied_mcp_admin_and_sibling_writes(method: str, route: str) -> None:
    with pytest.raises(HTTPException, match="user not allowed to access this route"):
        _internal_user_check(route, method, role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)


def test_user_connection_route_registration_order_wins_over_generic_credential_routes() -> None:
    """The :path placeholders in the generic CRUD routes could swallow the
    user_connection paths; the concrete routes must register (and match) first."""
    from starlette.routing import Match

    from litellm.proxy.credential_endpoints import endpoints as credential_endpoints
    from litellm.proxy.proxy_server import app

    for method, path, expected in (
        ("DELETE", "/credentials/foo/user_connection", credential_endpoints.delete_user_connection),
        ("POST", "/credentials/foo/user_connection/start", credential_endpoints.start_user_connection),
        ("POST", "/credentials/foo/user_connection/claude_code", credential_endpoints.claude_code_connection),
    ):
        scope = {"type": "http", "method": method, "path": path}
        match = next(
            (
                route
                for route in app.router.routes
                if hasattr(route, "matches") and route.matches(scope)[0] == Match.FULL
            ),
            None,
        )
        assert match is not None, f"no route matched {method} {path}"
        assert getattr(match, "endpoint", None) is expected


def _legacy_route_request(path: str, query_params: Mapping[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "query_string": urlencode(query_params).encode(),
            "headers": [],
        }
    )


def test_llm_api_route() -> None:
    assert (
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/v1/chat/completions",
            request=_legacy_route_request("/v1/chat/completions", {}),
            valid_token=UserAPIKeyAuth(api_key="test_key"),
            request_data={},
        )
        is None
    )


def test_key_info_route_allowed() -> None:
    assert (
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/key/info",
            request=_legacy_route_request("/key/info", {"key": "test_key"}),
            valid_token=UserAPIKeyAuth(api_key="test_key"),
            request_data={},
        )
        is None
    )


def test_user_info_route_allowed() -> None:
    assert (
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/user/info",
            request=_legacy_route_request("/user/info", {"user_id": "test_user"}),
            valid_token=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
            request_data={},
        )
        is None
    )


def test_user_info_route_forbidden() -> None:
    with pytest.raises(HTTPException) as exc_info:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route="/user/info",
            request=_legacy_route_request("/user/info", {"user_id": "wrong_user"}),
            valid_token=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
            request_data={},
        )
    assert exc_info.value.status_code == 403


@pytest.mark.parametrize(
    "user_role",
    [
        LitellmUserRoles.INTERNAL_USER,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    ],
)
@pytest.mark.parametrize(
    ("method", "route"), [("POST", "/telemetry/ui_events"), ("GET", "/telemetry/ui_events/enabled")]
)
def test_every_dashboard_role_can_send_telemetry_ui_events(
    user_role: LitellmUserRoles, method: str, route: str
) -> None:
    request: Final = MagicMock(spec=Request)
    request.method = method
    request.query_params = {}
    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=LiteLLM_UserTable(user_id="u", user_role=user_role.value),
            _user_role=user_role,
            route=route,
            request=request,
            valid_token=UserAPIKeyAuth(user_id="u", user_role=user_role),
            request_data={},
        )
    except HTTPException as exc:
        pytest.fail(f"{user_role.value} was denied {method} {route}: {exc.detail}")


@pytest.mark.parametrize(
    "route",
    [
        "/skill-hub/skills/{name}/versions",
        "/skill-hub/skills/{name}/versions/{version_id}",
        "/skill-hub/skills/{name}/versions/{version_id}/archive",
    ],
)
def test_member_can_reach_skill_history_visibility_checks(route: str) -> None:
    request: Final = MagicMock(spec=Request)
    request.method = "GET"
    request.query_params = {}
    try:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=LiteLLM_UserTable(user_id="reader", user_role=LitellmUserRoles.INTERNAL_USER.value),
            _user_role=LitellmUserRoles.INTERNAL_USER,
            route=route,
            request=request,
            valid_token=UserAPIKeyAuth(user_id="reader", user_role=LitellmUserRoles.INTERNAL_USER),
            request_data={},
        )
    except HTTPException as exc:
        pytest.fail(f"History visibility could not run: {exc.detail}")


def test_internal_users_can_discover_plugins_for_add_model_but_viewers_cannot() -> None:
    route: Final = "/model/provider_plugins"
    request: Final = Request({"type": "http", "method": "GET", "path": route, "headers": []})

    def discover(role: LitellmUserRoles) -> None:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=LiteLLM_UserTable(user_id="operator", user_role=role),
            _user_role=role,
            route=route,
            request=request,
            valid_token=UserAPIKeyAuth(user_id="operator", user_role=role),
            request_data={},
        )

    discover(LitellmUserRoles.INTERNAL_USER)
    with pytest.raises(ProxyException, match="Only proxy admin"):
        discover(LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)


@pytest.mark.parametrize("action", ["decide", "withdraw"])
@pytest.mark.parametrize("switch", [True, False])
def test_a_viewer_learns_nothing_about_a_change_it_cannot_decide(
    monkeypatch: pytest.MonkeyPatch, action: str, switch: bool
) -> None:
    switch_change_requests(monkeypatch, switch)
    with pytest.raises((HTTPException, ProxyException)) as refused:
        RouteChecks._check_proxy_admin_viewer_access(
            route=f"/v1/change_requests/any-id/{action}",
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
            request_data={},
            request=Request({"type": "http", "method": "POST", "path": "/", "headers": []}),
        )
    if switch:
        assert isinstance(refused.value, ProxyException)
        assert (refused.value.code, refused.value.param) == ("404", "change_request")
    else:  # as for any other write a viewer may not make
        assert isinstance(refused.value, HTTPException)
        assert refused.value.status_code == 403


@pytest.mark.parametrize(
    "route",
    ["/v1/change_requests/any-id/decide", "/v1/change_requests/any-id/withdraw", "/v1/agents/any-id/rollback"],
    ids=["decide", "withdraw", "rollback"],
)
@pytest.mark.parametrize("switch", [True, False])
def test_an_internal_viewer_learns_nothing_about_a_change_it_cannot_decide(
    monkeypatch: pytest.MonkeyPatch, route: str, switch: bool
) -> None:
    switch_change_requests(monkeypatch, switch)

    def check() -> None:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
            route=route,
            request=Request({"type": "http", "method": "POST", "path": route, "headers": [], "query_string": b""}),
            valid_token=UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY),
            request_data={},
        )

    if not switch:
        check()
        return
    with pytest.raises(ProxyException) as refused:
        check()
    assert (refused.value.code, refused.value.param) == ("404", "change_request")


@pytest.mark.parametrize(
    ("allowed", "reachable"), [("llm_api_routes", False), ("agent_routes", False), ("management_routes", True)]
)
@pytest.mark.parametrize("route", ["inventory", "stop", "sources", "sources/123", "sources/123/sync"])
def test_only_management_keys_reach_agent_discovery(route: str, allowed: str, reachable: bool) -> None:
    valid_token: Final = UserAPIKeyAuth(user_id="admin", allowed_routes=[allowed])
    path: Final = "/v1/agents/discovery/" + route
    if reachable:
        assert RouteChecks.is_virtual_key_allowed_to_call_route(path, valid_token, _mock_request("POST"))
        return
    with pytest.raises(HTTPException) as refused:
        RouteChecks.is_virtual_key_allowed_to_call_route(path, valid_token, _mock_request("POST"))
    assert refused.value.status_code == 403


_LLM_ROUTES_UNDER_CONFIGURED_PASS_THROUGHS: Final = (
    "/v1/live/sessions",
    "/v1/live/sessions/sess_1/attach",
    "/v1/containers/cntr_abc",
)


def _configured_pass_throughs(auth: bool) -> Mapping[str, Mapping[str, object]]:
    return {
        f"{endpoint_id}:subpath:{prefix}:DELETE,GET,PATCH,POST,PUT": {
            "endpoint_id": endpoint_id,
            "path": prefix,
            "type": "subpath",
            "auth": auth,
        }
        for endpoint_id, prefix in (("live-upstream", "/v1/live"), ("containers-upstream", "/v1/containers"))
    }


def _request_served_by(endpoint: object, route: str, method: str = "POST") -> Request:
    return Request(
        {"type": "http", "method": method, "path": route, "headers": [], "query_string": b"", "endpoint": endpoint}
    )


def _served_by_configured_pass_through(route: str, method: str = "POST") -> Request:
    def configured_pass_through() -> None: ...

    setattr(configured_pass_through, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)
    return _request_served_by(configured_pass_through, route, method)


def _served_by_builtin_handler(route: str) -> Request:
    def builtin_handler() -> None: ...

    return _request_served_by(builtin_handler, route)


def _outcome_for_internal_user_key(
    route: str,
    request: Request,
    valid_token: UserAPIKeyAuth,
    auth: bool,
    role: LitellmUserRoles = LitellmUserRoles.INTERNAL_USER,
) -> str:
    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            _configured_pass_throughs(auth),
        ),
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
    ):
        try:
            RouteChecks.non_proxy_admin_allowed_routes_check(
                user_obj=None,
                _user_role=role.value,
                route=route,
                request=request,
                valid_token=valid_token,
                request_data={},
            )
        except ProxyException as refused:
            return f"{refused.code}: {refused.message}"
        except HTTPException as refused:
            return f"{refused.status_code}: {refused.detail}"
    return "allowed"


def _internal_user_key(metadata: Mapping[str, object] | None = None) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_id="internal_user", user_role=LitellmUserRoles.INTERNAL_USER, metadata=metadata or {})


_GRANTED_KEY_METADATA: Final = {"allowed_passthrough_routes": ["/v1/live", "/v1/containers"]}


@pytest.mark.parametrize("route", _LLM_ROUTES_UNDER_CONFIGURED_PASS_THROUGHS)
def test_no_auth_pass_through_serving_an_llm_route_path_is_admin_only_for_an_ordinary_key(route: str):
    assert RouteChecks.is_llm_api_route(route=route)

    outcome: Final = _outcome_for_internal_user_key(
        route, _served_by_configured_pass_through(route), _internal_user_key(), auth=False
    )

    assert outcome.startswith("401: Authentication Error, Only proxy admin")


@pytest.mark.parametrize("route", _LLM_ROUTES_UNDER_CONFIGURED_PASS_THROUGHS)
def test_builtin_handler_keeps_serving_an_llm_route_to_an_ordinary_key(route: str):
    assert RouteChecks.is_llm_api_route(route=route)

    outcome: Final = _outcome_for_internal_user_key(
        route, _served_by_builtin_handler(route), _internal_user_key(), auth=False
    )

    assert outcome == "allowed"


@pytest.mark.parametrize("route", _LLM_ROUTES_UNDER_CONFIGURED_PASS_THROUGHS)
def test_no_auth_pass_through_admits_a_key_granted_the_path(route: str):
    outcome: Final = _outcome_for_internal_user_key(
        route, _served_by_configured_pass_through(route), _internal_user_key(_GRANTED_KEY_METADATA), auth=False
    )

    assert outcome == "allowed"


@pytest.mark.parametrize("route", _LLM_ROUTES_UNDER_CONFIGURED_PASS_THROUGHS)
def test_auth_pass_through_serving_an_llm_route_path_still_requires_its_own_grant(route: str):
    ungranted: Final = _outcome_for_internal_user_key(
        route, _served_by_configured_pass_through(route), _internal_user_key(), auth=True
    )
    granted: Final = _outcome_for_internal_user_key(
        route, _served_by_configured_pass_through(route), _internal_user_key(_GRANTED_KEY_METADATA), auth=True
    )

    assert ungranted.startswith("403: Key/team not allowed to access passthrough route")
    assert granted == "allowed"


_NON_LLM_SUBPATH_OF_CONFIGURED_PASS_THROUGH: Final = "/v1/live/qa_other"


@pytest.mark.parametrize("method", ("GET", "POST"))
@pytest.mark.parametrize("route", _LLM_ROUTES_UNDER_CONFIGURED_PASS_THROUGHS)
def test_admin_viewer_gets_the_same_answer_on_every_subpath_of_a_no_auth_pass_through(route: str, method: str):
    assert not RouteChecks.is_llm_api_route(route=_NON_LLM_SUBPATH_OF_CONFIGURED_PASS_THROUGH)
    viewer: Final = UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)

    def status_on(path: str) -> str:
        outcome: Final = _outcome_for_internal_user_key(
            path,
            _served_by_configured_pass_through(path, method),
            viewer,
            auth=False,
            role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        )
        return outcome.split(":", 1)[0]

    assert status_on(route) == status_on(_NON_LLM_SUBPATH_OF_CONFIGURED_PASS_THROUGH)


_BUILTIN_ALLOWANCE_ROUTES_UNDER_CONFIGURED_PASS_THROUGHS: Final = (
    "/v1/mcp/custom",
    "/mcp-rest/custom/x",
    "/lens/x",
    "/v1/models/abc",
)


@pytest.mark.parametrize("route", _BUILTIN_ALLOWANCE_ROUTES_UNDER_CONFIGURED_PASS_THROUGHS)
def test_built_in_route_allowances_do_not_open_a_path_a_configured_pass_through_serves(route: str):
    served_by_pass_through: Final = _outcome_for_internal_user_key(
        route, _served_by_configured_pass_through(route), _internal_user_key(), auth=False
    )
    served_by_builtin: Final = _outcome_for_internal_user_key(
        route, _served_by_builtin_handler(route), _internal_user_key(), auth=False
    )

    assert served_by_pass_through.startswith("401: Authentication Error, Only proxy admin")
    assert served_by_builtin == "allowed"


@pytest.mark.parametrize("route", _LLM_ROUTES_UNDER_CONFIGURED_PASS_THROUGHS)
def test_a_key_whose_allowed_routes_reach_a_configured_pass_through_path_is_admitted(route: str):
    key: Final = UserAPIKeyAuth(
        user_id="internal_user",
        user_role=LitellmUserRoles.INTERNAL_USER,
        allowed_routes=["/v1/live", "/v1/containers/*"],
    )

    outcome: Final = _outcome_for_internal_user_key(route, _served_by_configured_pass_through(route), key, auth=False)

    assert outcome == "allowed"


def test_a_jwt_team_granted_the_path_in_team_allowed_routes_is_admitted():
    jwt_team_token: Final = UserAPIKeyAuth(
        user_id="internal_user",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id="team-a",
        jwt_claims={"sub": "internal_user"},
    )
    route: Final = "/v1/live/sessions"

    with patch(
        "litellm.proxy.proxy_server.litellm_jwtauth",
        LiteLLM_JWTAuth(team_allowed_routes=["openai_routes", "/v1/live/*"]),
    ):
        granted: Final = _outcome_for_internal_user_key(
            route, _served_by_configured_pass_through(route), jwt_team_token, auth=False
        )
    with patch("litellm.proxy.proxy_server.litellm_jwtauth", LiteLLM_JWTAuth(team_allowed_routes=["openai_routes"])):
        route_groups_only: Final = _outcome_for_internal_user_key(
            route, _served_by_configured_pass_through(route), jwt_team_token, auth=False
        )

    assert granted == "allowed"
    assert route_groups_only.startswith("401: Authentication Error, Only proxy admin")


def test_an_admin_viewer_granted_the_path_may_write_while_an_ungranted_viewer_may_not():
    route: Final = "/v1/live/sessions"

    def viewer_outcome(metadata: Mapping[str, object]) -> str:
        return _outcome_for_internal_user_key(
            route,
            _served_by_configured_pass_through(route),
            UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, metadata=metadata),
            auth=False,
            role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        )

    assert viewer_outcome({"allowed_passthrough_routes": ["/v1/live"]}) == "allowed"
    assert viewer_outcome({}).startswith("403")


def test_a_denied_passthrough_route_wins_over_a_grant_on_a_configured_pass_through():
    route: Final = "/v1/live/sessions"
    key: Final = _internal_user_key(
        {"allowed_passthrough_routes": ["/v1/live"], "denied_passthrough_routes": ["/v1/live/sessions"]}
    )

    outcome: Final = _outcome_for_internal_user_key(route, _served_by_configured_pass_through(route), key, auth=False)

    assert outcome.startswith("403")
    assert "denied_passthrough_routes" in outcome


@pytest.mark.parametrize(
    "route",
    ["/v1/live/public/../admin", "/v1/live/public/%2e%2e/admin", "/v1/live/public%2F..%2Fadmin"],
    ids=["dot-segments", "encoded-dot-segments", "encoded-slashes"],
)
def test_key_allowed_routes_are_matched_against_the_path_the_pass_through_forwards(route: str):
    key: Final = UserAPIKeyAuth(
        user_id="internal_user", user_role=LitellmUserRoles.INTERNAL_USER, allowed_routes=["/v1/live/public"]
    )

    outcome: Final = _outcome_for_internal_user_key(route, _served_by_configured_pass_through(route), key, auth=False)

    assert outcome.startswith("401: Authentication Error, Only proxy admin")


def _key_route_check_outcome(route: str, auth: bool) -> str:
    key: Final = UserAPIKeyAuth(
        user_id="internal_user",
        user_role=LitellmUserRoles.INTERNAL_USER,
        allowed_routes=["/v1/live/public"],
        metadata={"allowed_passthrough_routes": ["/v1/live"]},
    )
    with patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
        _configured_pass_throughs(auth),
    ):
        try:
            RouteChecks.should_call_route(
                route=route, valid_token=key, request=_served_by_configured_pass_through(route)
            )
        except HTTPException as refused:
            return f"{refused.status_code}: {refused.detail}"
    return "allowed"


@pytest.mark.parametrize("auth", [True, False], ids=["auth-true", "auth-unset"])
@pytest.mark.parametrize(
    "route",
    [
        "/v1/live/public/../sessions",
        "/v1/live/public/%2e%2e/sessions",
        "/v1/live/public%2F..%2Fsessions",
        "/v1/live/public%2Fsessions",
    ],
    ids=["dot-segments", "encoded-dot-segments", "encoded-slashes", "escaped-slash-the-upstream-may-keep"],
)
def test_a_key_own_allowed_routes_hold_on_every_path_a_pass_through_forwards(route: str, auth: bool):
    outcome: Final = _key_route_check_outcome(route, auth)

    assert outcome.startswith("403: Virtual key is not allowed to call this route"), outcome
    assert outcome.endswith(f"Tried to call route: {route}")


@pytest.mark.parametrize("auth", [True, False], ids=["auth-true", "auth-unset"])
def test_a_key_own_allowed_routes_still_reach_the_granted_subpath(auth: bool):
    assert _key_route_check_outcome("/v1/live/public/x", auth) == "allowed"


def test_a_key_own_allowed_routes_hold_on_a_provider_pass_through_behind_a_root_path(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("SERVER_ROOT_PATH", "/litellm")
    key: Final = UserAPIKeyAuth(
        user_id="internal_user",
        user_role=LitellmUserRoles.INTERNAL_USER,
        allowed_routes=["/openai/v1/chat/completions"],
    )

    with pytest.raises(HTTPException) as refused:
        RouteChecks.should_call_route(route="/openai/v1/chat/completions/../../models", valid_token=key)

    assert refused.value.status_code == 403


def test_a_key_own_allowed_routes_match_a_builtin_route_under_a_configured_pass_through_as_it_arrived():
    route: Final = "/v1/containers/abc%2Fdef"
    key: Final = UserAPIKeyAuth(
        user_id="internal_user", user_role=LitellmUserRoles.INTERNAL_USER, allowed_routes=[route]
    )

    with patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
        _configured_pass_throughs(auth=True),
    ):
        allowed: Final = RouteChecks.should_call_route(
            route=route, valid_token=key, request=_served_by_builtin_handler(route)
        )

    assert allowed is True


def _route_check_outcome_on_the_live_registry(route: str, request: Request, valid_token: UserAPIKeyAuth) -> str:
    with patch("litellm.proxy.utils.get_server_root_path", return_value="/"):
        try:
            RouteChecks.non_proxy_admin_allowed_routes_check(
                user_obj=None,
                _user_role=LitellmUserRoles.INTERNAL_USER.value,
                route=route,
                request=request,
                valid_token=valid_token,
                request_data={},
            )
        except ProxyException as refused:
            return str(refused.code)
    return "allowed"


@pytest.mark.asyncio
@pytest.mark.parametrize(("auth_setting", "expected"), ((False, "allowed"), (None, "401")), ids=("auth-false", "unset"))
async def test_an_explicit_auth_false_pass_through_keeps_its_answer_while_an_unset_one_is_admin_only(
    auth_setting: bool | None, expected: str
):
    endpoint_id: Final = "opt-out-check"
    raw: Final[dict[str, object]] = {
        "id": endpoint_id,
        "path": "/v1/live",
        "target": "http://127.0.0.1:9/live",
        "include_subpath": True,
    }
    endpoint: Final = raw if auth_setting is None else {**raw, "auth": auth_setting}
    route: Final = "/v1/live/sessions"
    await _register_pass_through_endpoint(endpoint=endpoint, app=FastAPI(), premium_user=False, visited_endpoints=set())
    try:
        outcome: Final = _route_check_outcome_on_the_live_registry(
            route, _served_by_configured_pass_through(route), _internal_user_key()
        )
    finally:
        InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id=endpoint_id)

    assert outcome == expected


_NARROW_AUTH_FALSE_ENTRY: Final[dict[str, object]] = {
    "id": "overlap-narrow",
    "path": "/v1/live",
    "target": "http://127.0.0.1:9/live",
    "include_subpath": True,
    "auth": False,
}
_BROAD_AUTH_UNSET_ENTRY: Final[dict[str, object]] = {
    "id": "overlap-broad",
    "path": "/v1",
    "target": "http://127.0.0.1:9/v1",
    "include_subpath": True,
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "expected"),
    (
        ((_NARROW_AUTH_FALSE_ENTRY, _BROAD_AUTH_UNSET_ENTRY), "allowed"),
        ((_BROAD_AUTH_UNSET_ENTRY, _NARROW_AUTH_FALSE_ENTRY), "401"),
    ),
    ids=("auth-false-entry-forwards", "auth-unset-entry-forwards"),
)
async def test_the_pass_through_entry_that_forwards_decides_when_entries_overlap(
    listed: tuple[dict[str, object], ...], expected: str
):
    route: Final = "/v1/live/sessions"
    for endpoint in listed:
        await _register_pass_through_endpoint(
            endpoint=dict(endpoint), app=FastAPI(), premium_user=False, visited_endpoints=set()
        )
    try:
        outcome: Final = _route_check_outcome_on_the_live_registry(
            route, _served_by_configured_pass_through(route), _internal_user_key()
        )
    finally:
        for endpoint in listed:
            InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id=str(endpoint["id"]))

    assert outcome == expected

