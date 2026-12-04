from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import MCPApprovalStatus, NewMCPServerRequest, UpdateMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.auth.mcp_rbac import (
    MCPCapability,
    MCPRBACSettings,
    assert_delegated_server_eligible,
    assert_reviewable_submission,
    check_diagnostics_rate_limit,
    check_scoped_mcp_route_access,
    get_assignable_mcp_roles,
    has_capability,
    is_scoped_mcp_role,
    is_valid_assignable_mcp_role,
    project_server_for_scoped_role,
    reset_diagnostics_rate_limit_state,
    resolve_user_capabilities,
    validate_delegated_create_payload,
    validate_delegated_update_payload,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.proxy.auth.user_roles import LitellmUserRoles


def _make_auth(role: str | None, user_id: str = "u-1") -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-test", user_id=user_id, user_role=role)


def _enabled_settings(**overrides: object) -> MCPRBACSettings:
    base: dict[str, object] = {
        "enabled": True,
        "strict_audit": True,
        "allowed_destinations": ("mcp.allowed.example.com", "*.corp.example.com"),
        "diagnostics_rate_limit_per_minute": 3,
    }
    base.update(overrides)
    return MCPRBACSettings.model_validate(base)


def test_disabled_by_default_fails_closed_for_scoped_and_custom_roles() -> None:
    disabled = MCPRBACSettings(enabled=False)
    for role in (
        LitellmUserRoles.MCP_ADMIN.value,
        LitellmUserRoles.MCP_OPERATOR.value,
        LitellmUserRoles.MCP_SECURITY_REVIEWER.value,
        LitellmUserRoles.MCP_AUDITOR.value,
        "custom_mcp_triage",
    ):
        auth = _make_auth(role)
        assert is_scoped_mcp_role(role, settings=disabled) is True
        assert resolve_user_capabilities(auth, settings=disabled) == frozenset()
        assert has_capability(auth, MCPCapability.MCP_INVENTORY_READ, settings=disabled) is False
        assert is_valid_assignable_mcp_role(role, settings=disabled) is False

    assert get_assignable_mcp_roles(settings=disabled) == {}


def test_builtin_four_mcp_roles_capability_matrix() -> None:
    settings = _enabled_settings()

    admin = _make_auth(LitellmUserRoles.MCP_ADMIN.value)
    assert has_capability(admin, MCPCapability.MCP_REGISTRY_WRITE, settings=settings) is True
    assert has_capability(admin, MCPCapability.MCP_CONFIG_READ, settings=settings) is True
    assert has_capability(admin, MCPCapability.MCP_SUBMISSION_DECIDE, settings=settings) is False
    assert has_capability(admin, MCPCapability.MCP_AUDIT_READ, settings=settings) is False

    operator = _make_auth(LitellmUserRoles.MCP_OPERATOR.value)
    assert has_capability(operator, MCPCapability.MCP_INVENTORY_READ, settings=settings) is True
    assert has_capability(operator, MCPCapability.MCP_HEALTH_READ, settings=settings) is True
    assert has_capability(operator, MCPCapability.MCP_DIAGNOSTICS_RUN, settings=settings) is True
    assert has_capability(operator, MCPCapability.MCP_TOOLSET_READ, settings=settings) is True
    assert has_capability(operator, MCPCapability.MCP_REGISTRY_WRITE, settings=settings) is False
    assert has_capability(operator, MCPCapability.MCP_CONFIG_READ, settings=settings) is False

    reviewer = _make_auth(LitellmUserRoles.MCP_SECURITY_REVIEWER.value)
    assert has_capability(reviewer, MCPCapability.MCP_SUBMISSION_READ, settings=settings) is True
    assert has_capability(reviewer, MCPCapability.MCP_SUBMISSION_DECIDE, settings=settings) is True
    assert has_capability(reviewer, MCPCapability.MCP_REGISTRY_WRITE, settings=settings) is False
    assert has_capability(reviewer, MCPCapability.MCP_DIAGNOSTICS_RUN, settings=settings) is False

    auditor = _make_auth(LitellmUserRoles.MCP_AUDITOR.value)
    assert has_capability(auditor, MCPCapability.MCP_AUDIT_READ, settings=settings) is True
    assert has_capability(auditor, MCPCapability.MCP_INVENTORY_READ, settings=settings) is True
    assert has_capability(auditor, MCPCapability.MCP_REGISTRY_WRITE, settings=settings) is False
    assert has_capability(auditor, MCPCapability.MCP_DIAGNOSTICS_RUN, settings=settings) is False


def test_custom_role_capabilities_and_resource_id_scoping() -> None:
    settings = _enabled_settings(
        custom_roles={
            "mcp_regional_ops": {
                "description": "Regional MCP operator",
                "ui_label": "Regional MCP Operator",
                "capabilities": [
                    "mcp.workspace.read",
                    "mcp.inventory.read",
                    "mcp.diagnostics.run",
                ],
                "allowed_resource_ids": ["srv-us-1", "srv-us-2"],
            }
        }
    )

    assert is_scoped_mcp_role("mcp_regional_ops", settings=settings) is True
    assert is_valid_assignable_mcp_role("mcp_regional_ops", settings=settings) is True
    assert "mcp_regional_ops" in get_assignable_mcp_roles(settings=settings)

    user = _make_auth("mcp_regional_ops")
    assert has_capability(user, MCPCapability.MCP_DIAGNOSTICS_RUN, resource_id="srv-us-1", settings=settings) is True
    assert has_capability(user, MCPCapability.MCP_DIAGNOSTICS_RUN, resource_id="srv-eu-9", settings=settings) is False
    assert has_capability(user, MCPCapability.MCP_REGISTRY_WRITE, resource_id="srv-us-1", settings=settings) is False


def test_custom_role_cannot_override_builtin_role_name() -> None:
    with pytest.raises(ValueError, match="cannot override built-in role"):
        _enabled_settings(
            custom_roles={
                "proxy_admin": {
                    "capabilities": ["mcp.inventory.read"],
                }
            }
        )


def test_route_checks_default_deny_and_exact_method_template_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _enabled_settings()
    monkeypatch.setattr("litellm.proxy.auth.mcp_rbac.get_mcp_rbac_settings", lambda: settings)

    operator = _make_auth(LitellmUserRoles.MCP_OPERATOR.value, user_id="op-1")

    def _mock_request(method: str, path_template: str, query: dict[str, str] | None = None, path_params: dict[str, str] | None = None) -> MagicMock:
        req = MagicMock()
        req.method = method
        req.route = MagicMock()
        req.route.path = path_template
        req.scope = {"route": req.route}
        req.query_params = query or {}
        req.path_params = path_params or {}
        return req

    # Allowed: diagnostics for operator
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=None,
        _user_role=LitellmUserRoles.MCP_OPERATOR,
        valid_token=operator,
        route="/v1/mcp/server/srv-1/diagnostics",
        request=_mock_request("POST", "/v1/mcp/server/{server_id}/diagnostics", path_params={"server_id": "srv-1"}),
        request_data={},
    )

    # Allowed: self /user/info
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=None,
        _user_role=LitellmUserRoles.MCP_OPERATOR,
        valid_token=operator,
        route="/user/info",
        request=_mock_request("GET", "/user/info", query={"user_id": "op-1"}),
        request_data={},
    )

    # Denied: another user's /user/info
    with pytest.raises(HTTPException) as exc:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.MCP_OPERATOR,
            valid_token=operator,
            route="/user/info",
            request=_mock_request("GET", "/user/info", query={"user_id": "other-user"}),
            request_data={},
        )
    assert exc.value.status_code == 403

    # Denied: LLM inference, key generation, global audit, MCP data-plane, and registry writes
    for method, template, path in (
        ("POST", "/v1/chat/completions", "/v1/chat/completions"),
        ("POST", "/key/generate", "/key/generate"),
        ("GET", "/audit", "/audit"),
        ("POST", "/v1/mcp/server", "/v1/mcp/server"),
        ("POST", "/mcp-rest/tools/call", "/mcp-rest/tools/call"),
    ):
        with pytest.raises(HTTPException) as denied:
            RouteChecks.non_proxy_admin_allowed_routes_check(
                user_obj=None,
                _user_role=LitellmUserRoles.MCP_OPERATOR,
                valid_token=operator,
                route=path,
                request=_mock_request(method, template),
                request_data={},
            )
        assert denied.value.status_code == 403


def test_delegated_create_payload_enforces_allowlist_and_destination_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _enabled_settings()

    valid = NewMCPServerRequest(
        server_name="billing_mcp",
        alias="billing",
        description="Read-only billing server",
        transport=MCPTransport.http,
        url="https://mcp.allowed.example.com/mcp",
        auth_type=MCPAuth.none,
        allowed_tools=["get_invoice"],
    )
    validate_delegated_create_payload(valid, settings=settings)

    # Forbidden credential field
    with pytest.raises(HTTPException) as cred_exc:
        validate_delegated_create_payload(
            NewMCPServerRequest(
                server_name="bad_creds",
                transport=MCPTransport.http,
                url="https://mcp.allowed.example.com/mcp",
                auth_type=MCPAuth.none,
                static_headers={"Authorization": "Bearer secret"},
            ),
            settings=settings,
        )
    assert cred_exc.value.status_code == 403

    # Forbidden stdio transport (even when proxy enables stdio)
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
    with pytest.raises(HTTPException) as stdio_exc:
        validate_delegated_create_payload(
            NewMCPServerRequest(
                server_name="bad_stdio",
                transport=MCPTransport.stdio,
                command="npx",
                args=["-y", "@modelcontextprotocol/server-memory"],
                auth_type=MCPAuth.none,
            ),
            settings=settings,
        )
    assert stdio_exc.value.status_code == 403

    # Non-allowlisted destination
    with pytest.raises(HTTPException) as host_exc:
        validate_delegated_create_payload(
            NewMCPServerRequest(
                server_name="bad_host",
                transport=MCPTransport.http,
                url="https://evil.attacker.example.org/mcp",
                auth_type=MCPAuth.none,
            ),
            settings=settings,
        )
    assert host_exc.value.status_code == 403

    # Private/loopback IP destination rejected
    with pytest.raises(HTTPException) as ip_exc:
        validate_delegated_create_payload(
            NewMCPServerRequest(
                server_name="bad_ip",
                transport=MCPTransport.http,
                url="http://127.0.0.1:8080/mcp",
                auth_type=MCPAuth.none,
            ),
            settings=settings,
        )
    assert ip_exc.value.status_code == 403


def test_delegated_update_blocks_tool_widening_and_redacted_projection_strips_secrets() -> None:
    settings = _enabled_settings()
    existing = LiteLLM_MCPServerTable(
        server_id="srv-1",
        server_name="billing_mcp",
        alias="billing",
        transport=MCPTransport.http,
        url="https://user:pass@mcp.allowed.example.com/mcp?token=topsecret",
        auth_type=MCPAuth.none,
        approval_status=MCPApprovalStatus.active,
        allowed_tools=["get_invoice", "list_invoices"],
        static_headers={"X-Secret": "super-secret"},
        credentials={"auth_value": "bearer-secret", "client_secret": "oauth-secret"},
    )

    # Redacted projection must strip secrets and URL credentials/query
    projected = project_server_for_scoped_role(existing, include_config=True)
    assert projected.static_headers is None
    assert projected.credentials is None
    assert projected.url == "https://mcp.allowed.example.com"
    assert projected.allowed_tools == ["get_invoice", "list_invoices"]

    # Eligible server check fails on credentialed server
    with pytest.raises(HTTPException) as elig_exc:
        assert_delegated_server_eligible(existing, settings=settings)
    assert elig_exc.value.status_code == 403

    clean_existing = existing.model_copy(
        update={
            "url": "https://mcp.allowed.example.com/mcp",
            "static_headers": None,
            "credentials": None,
        }
    )
    # Narrowing allowed_tools succeeds
    validate_delegated_update_payload(
        UpdateMCPServerRequest(server_id="srv-1", allowed_tools=["get_invoice"]),
        fields_set={"server_id", "allowed_tools"},
        existing=clean_existing,
        settings=settings,
    )

    # Widening allowed_tools fails
    with pytest.raises(HTTPException) as widen_exc:
        validate_delegated_update_payload(
            UpdateMCPServerRequest(server_id="srv-1", allowed_tools=["get_invoice", "delete_all"]),
            fields_set={"server_id", "allowed_tools"},
            existing=clean_existing,
            settings=settings,
        )
    assert widen_exc.value.status_code == 403


def test_reviewable_submission_guard_and_diagnostics_rate_limit() -> None:
    non_submission = LiteLLM_MCPServerTable(
        server_id="srv-active",
        server_name="active_srv",
        transport=MCPTransport.http,
        approval_status=MCPApprovalStatus.active,
    )
    with pytest.raises(HTTPException) as exc:
        assert_reviewable_submission(non_submission)
    assert exc.value.status_code == 403

    pending = non_submission.model_copy(
        update={"approval_status": MCPApprovalStatus.pending_review, "submitted_by": "u-submitter"}
    )
    assert_reviewable_submission(pending)

    settings = _enabled_settings(diagnostics_rate_limit_per_minute=2)
    reset_diagnostics_rate_limit_state()
    check_diagnostics_rate_limit("actor-1", settings=settings)
    check_diagnostics_rate_limit("actor-1", settings=settings)
    with pytest.raises(HTTPException) as rl_exc:
        check_diagnostics_rate_limit("actor-1", settings=settings)
    assert rl_exc.value.status_code == 429
    reset_diagnostics_rate_limit_state()


def test_check_scoped_mcp_route_access_requires_registered_route_template() -> None:
    settings = _enabled_settings()
    auditor = _make_auth(LitellmUserRoles.MCP_AUDITOR.value)
    check_scoped_mcp_route_access(
        auditor,
        method="GET",
        route_template="/v1/mcp/audit",
        request_path="/v1/mcp/audit",
        settings=settings,
    )
    with pytest.raises(HTTPException) as exc:
        check_scoped_mcp_route_access(
            auditor,
            method="GET",
            route_template=None,
            request_path="/v1/mcp/audit",
            settings=settings,
        )
    assert exc.value.status_code == 403


def test_effective_user_role_preserves_configured_custom_mcp_role(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.auth.auth_checks import effective_user_role
    from litellm.proxy.auth.mcp_rbac import get_mcp_rbac_settings

    custom_settings = get_mcp_rbac_settings(
        {
            "mcp_rbac": {
                "enabled": True,
                "custom_roles": {
                    "mcp_ops_custom": {
                        "capabilities": ["mcp.workspace.read", "mcp.diagnostics.run"],
                    }
                },
            }
        }
    )
    monkeypatch.setattr("litellm.proxy.auth.mcp_rbac.get_mcp_rbac_settings", lambda: custom_settings)
    assert effective_user_role("mcp_ops_custom") == "mcp_ops_custom"
    assert effective_user_role("mcp_admin") == LitellmUserRoles.MCP_ADMIN
    assert effective_user_role("unknown_role_not_configured") == LitellmUserRoles.INTERNAL_USER
