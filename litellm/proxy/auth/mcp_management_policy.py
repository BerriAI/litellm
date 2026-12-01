from enum import Enum
from types import MappingProxyType
from typing import Final

from fastapi import HTTPException

from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import MCP_MANAGEMENT_ROLES, LitellmUserRoles


class MCPManagementPermission(str, Enum):
    WORKSPACE_READ = "mcp.workspace.read"
    INVENTORY_READ = "mcp.inventory.read"
    CONFIG_READ = "mcp.config.read"
    HEALTH_READ = "mcp.health.read"
    DIAGNOSTICS_RUN = "mcp.diagnostics.run"
    REGISTRY_WRITE = "mcp.registry.write"
    SUBMISSION_READ = "mcp.submission.read"
    SUBMISSION_DECIDE = "mcp.submission.decide"
    TOOLSET_READ = "mcp.toolset.read"
    AUDIT_READ = "mcp.audit.read"


_P: Final = MCPManagementPermission
_A: Final = LitellmUserRoles.MCP_ADMIN
_O: Final = LitellmUserRoles.MCP_OPERATOR
_R: Final = LitellmUserRoles.MCP_SECURITY_REVIEWER
_U: Final = LitellmUserRoles.MCP_AUDITOR
PERMISSION_ROLES: Final = MappingProxyType(
    {
        _P.WORKSPACE_READ: MCP_MANAGEMENT_ROLES,
        _P.INVENTORY_READ: MCP_MANAGEMENT_ROLES,
        _P.CONFIG_READ: frozenset((_A, _R)),
        _P.HEALTH_READ: MCP_MANAGEMENT_ROLES,
        _P.DIAGNOSTICS_RUN: frozenset((_O,)),
        _P.REGISTRY_WRITE: frozenset((_A,)),
        _P.SUBMISSION_READ: frozenset((_R,)),
        _P.SUBMISSION_DECIDE: frozenset((_R,)),
        _P.TOOLSET_READ: frozenset((_A, _R, _U)),
        _P.AUDIT_READ: frozenset((_U,)),
    }
)
ROUTE_PERMISSIONS: Final = MappingProxyType(
    {
        ("GET", "/v1/mcp/management-capabilities"): _P.WORKSPACE_READ,
        ("GET", "/v1/mcp/server"): _P.INVENTORY_READ,
        ("GET", "/v1/mcp/server/{server_id}"): _P.INVENTORY_READ,
        ("GET", "/v1/mcp/server/health"): _P.HEALTH_READ,
        ("POST", "/v1/mcp/server/{server_id}/diagnostics"): _P.DIAGNOSTICS_RUN,
        ("POST", "/v1/mcp/server"): _P.REGISTRY_WRITE,
        ("PUT", "/v1/mcp/server"): _P.REGISTRY_WRITE,
        ("DELETE", "/v1/mcp/server/{server_id}"): _P.REGISTRY_WRITE,
        ("POST", "/v1/mcp/server/import"): _P.REGISTRY_WRITE,
        ("GET", "/v1/mcp/server/submissions"): _P.SUBMISSION_READ,
        ("PUT", "/v1/mcp/server/{server_id}/approve"): _P.SUBMISSION_DECIDE,
        ("PUT", "/v1/mcp/server/{server_id}/reject"): _P.SUBMISSION_DECIDE,
        ("GET", "/v1/mcp/toolset"): _P.TOOLSET_READ,
        ("GET", "/v1/mcp/toolset/{toolset_id}"): _P.TOOLSET_READ,
        ("GET", "/v1/mcp/audit"): _P.AUDIT_READ,
        ("GET", "/v1/mcp/audit/{event_id}"): _P.AUDIT_READ,
    }
)


def permissions_for_role(role: LitellmUserRoles | None) -> frozenset[MCPManagementPermission]:
    return frozenset(permission for permission, roles in PERMISSION_ROLES.items() if role in roles)


def mcp_management_rbac_enabled() -> bool:
    from litellm.proxy.proxy_server import general_settings_view

    return general_settings_view().get("enable_mcp_management_rbac") is True


def scoped_mcp_permissions(auth: UserAPIKeyAuth) -> frozenset[MCPManagementPermission] | None:
    if auth.user_role not in MCP_MANAGEMENT_ROLES:
        return None
    if not mcp_management_rbac_enabled() or auth.verified_mcp_management_session is not auth.user_role:
        raise HTTPException(status_code=403, detail="MCP management access denied")
    return permissions_for_role(auth.user_role)


def authorize_mcp_management_route(
    auth: UserAPIKeyAuth,
    method: str,
    template: str | None,
    *,
    enabled: bool,
    current_role: LitellmUserRoles | None = None,
) -> bool:
    if auth.user_role not in MCP_MANAGEMENT_ROLES and current_role not in MCP_MANAGEMENT_ROLES:
        return False
    permission: Final = ROUTE_PERMISSIONS.get((method, template)) if template is not None else None
    if (
        not enabled
        or auth.verified_mcp_management_session is not auth.user_role
        or current_role not in (None, auth.user_role)
    ):
        raise HTTPException(status_code=403, detail="MCP management access denied")
    if permission is None or auth.user_role not in PERMISSION_ROLES[permission]:
        raise HTTPException(status_code=403, detail="MCP management access denied")
    return True
