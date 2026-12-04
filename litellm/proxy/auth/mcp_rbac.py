from __future__ import annotations

import ipaddress
import time
from collections import deque
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from enum import Enum
from types import MappingProxyType
from typing import Final
from urllib.parse import ParseResult, urlparse

from fastapi import HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import MCPApprovalStatus, UserAPIKeyAuth
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.proxy.auth.user_roles import LitellmUserRoles


class MCPCapability(str, Enum):
    MCP_WORKSPACE_READ = "mcp.workspace.read"
    MCP_INVENTORY_READ = "mcp.inventory.read"
    MCP_CONFIG_READ = "mcp.config.read"
    MCP_HEALTH_READ = "mcp.health.read"
    MCP_DIAGNOSTICS_RUN = "mcp.diagnostics.run"
    MCP_REGISTRY_WRITE = "mcp.registry.write"
    MCP_SUBMISSION_READ = "mcp.submission.read"
    MCP_SUBMISSION_DECIDE = "mcp.submission.decide"
    MCP_TOOLSET_READ = "mcp.toolset.read"
    MCP_AUDIT_READ = "mcp.audit.read"


ALL_MCP_CAPABILITIES: Final[frozenset[MCPCapability]] = frozenset(MCPCapability)

BUILTIN_SCOPED_MCP_ROLES: Final[frozenset[str]] = frozenset(
    {
        LitellmUserRoles.MCP_ADMIN.value,
        LitellmUserRoles.MCP_OPERATOR.value,
        LitellmUserRoles.MCP_SECURITY_REVIEWER.value,
        LitellmUserRoles.MCP_AUDITOR.value,
    }
)

LEGACY_BUILTIN_ROLES: Final[frozenset[str]] = frozenset(
    {
        LitellmUserRoles.PROXY_ADMIN.value,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
        LitellmUserRoles.ORG_ADMIN.value,
        LitellmUserRoles.INTERNAL_USER.value,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
        LitellmUserRoles.TEAM.value,
        LitellmUserRoles.CUSTOMER.value,
    }
)

RESERVED_ROLE_NAMES: Final[frozenset[str]] = LEGACY_BUILTIN_ROLES | BUILTIN_SCOPED_MCP_ROLES

BUILTIN_ROLE_CAPABILITIES: Final[Mapping[str, frozenset[MCPCapability]]] = MappingProxyType(
    {
        LitellmUserRoles.PROXY_ADMIN.value: ALL_MCP_CAPABILITIES,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value: frozenset(
            {
                MCPCapability.MCP_WORKSPACE_READ,
                MCPCapability.MCP_INVENTORY_READ,
                MCPCapability.MCP_CONFIG_READ,
                MCPCapability.MCP_HEALTH_READ,
                MCPCapability.MCP_SUBMISSION_READ,
                MCPCapability.MCP_TOOLSET_READ,
                MCPCapability.MCP_AUDIT_READ,
            }
        ),
        LitellmUserRoles.ORG_ADMIN.value: frozenset(),
        LitellmUserRoles.INTERNAL_USER.value: frozenset(),
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value: frozenset(),
        LitellmUserRoles.TEAM.value: frozenset(),
        LitellmUserRoles.CUSTOMER.value: frozenset(),
        LitellmUserRoles.MCP_ADMIN.value: frozenset(
            {
                MCPCapability.MCP_WORKSPACE_READ,
                MCPCapability.MCP_INVENTORY_READ,
                MCPCapability.MCP_CONFIG_READ,
                MCPCapability.MCP_HEALTH_READ,
                MCPCapability.MCP_REGISTRY_WRITE,
                MCPCapability.MCP_TOOLSET_READ,
            }
        ),
        LitellmUserRoles.MCP_OPERATOR.value: frozenset(
            {
                MCPCapability.MCP_WORKSPACE_READ,
                MCPCapability.MCP_INVENTORY_READ,
                MCPCapability.MCP_HEALTH_READ,
                MCPCapability.MCP_DIAGNOSTICS_RUN,
                MCPCapability.MCP_TOOLSET_READ,
            }
        ),
        LitellmUserRoles.MCP_SECURITY_REVIEWER.value: frozenset(
            {
                MCPCapability.MCP_WORKSPACE_READ,
                MCPCapability.MCP_INVENTORY_READ,
                MCPCapability.MCP_CONFIG_READ,
                MCPCapability.MCP_HEALTH_READ,
                MCPCapability.MCP_SUBMISSION_READ,
                MCPCapability.MCP_SUBMISSION_DECIDE,
                MCPCapability.MCP_TOOLSET_READ,
            }
        ),
        LitellmUserRoles.MCP_AUDITOR.value: frozenset(
            {
                MCPCapability.MCP_WORKSPACE_READ,
                MCPCapability.MCP_INVENTORY_READ,
                MCPCapability.MCP_HEALTH_READ,
                MCPCapability.MCP_TOOLSET_READ,
                MCPCapability.MCP_AUDIT_READ,
            }
        ),
    }
)


_OBJECT_TUPLE_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_STRING_OBJECT_MAP_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


class CustomRoleDefinition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    capabilities: frozenset[MCPCapability] = Field(default_factory=frozenset)
    description: str = ""
    ui_label: str = ""
    allowed_resource_ids: frozenset[str] | None = None

    @field_validator("capabilities", mode="before")
    @classmethod
    def _parse_capabilities(cls, value: object) -> frozenset[MCPCapability]:
        if isinstance(value, (list, tuple, set, frozenset)):
            raw_items: Final = _OBJECT_TUPLE_ADAPTER.validate_python(value)
            parsed: Final[tuple[MCPCapability, ...]] = tuple(
                item if isinstance(item, MCPCapability) else MCPCapability(str(item))
                for item in raw_items
            )
            return frozenset(parsed)
        raise ValueError("capabilities must be a list of valid MCPCapability names")

    @field_validator("allowed_resource_ids", mode="before")
    @classmethod
    def _parse_resource_ids(cls, value: object) -> frozenset[str] | None:
        if value is None:
            return None
        if isinstance(value, (list, tuple, set, frozenset)):
            raw_items: Final = _OBJECT_TUPLE_ADAPTER.validate_python(value)
            return frozenset(str(item).strip() for item in raw_items if str(item).strip())
        raise ValueError("allowed_resource_ids must be a list of resource ID strings")


class MCPRBACSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    strict_audit: bool = False
    custom_roles: Mapping[str, CustomRoleDefinition] = Field(default_factory=lambda: MappingProxyType({}))
    allowed_destinations: tuple[str, ...] = ()
    diagnostics_rate_limit_per_minute: int = Field(default=10, ge=1, le=600)

    @field_validator("custom_roles", mode="after")
    @classmethod
    def _validate_custom_role_names(
        cls,
        value: Mapping[str, CustomRoleDefinition],
    ) -> Mapping[str, CustomRoleDefinition]:
        for role_name in value:
            normalized = role_name.strip()
            if not normalized or normalized != role_name:
                raise ValueError(f"Custom role name {role_name!r} must be non-empty without surrounding whitespace")
            if normalized in RESERVED_ROLE_NAMES:
                raise ValueError(f"Custom role {normalized!r} cannot override built-in role")
        return MappingProxyType(dict(value))

    @field_validator("allowed_destinations", mode="before")
    @classmethod
    def _parse_destinations(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, (list, tuple, set, frozenset)):
            raw_items: Final = _OBJECT_TUPLE_ADAPTER.validate_python(value)
            return tuple(str(item).strip() for item in raw_items if str(item).strip())
        raise ValueError("allowed_destinations must be a list of host or origin patterns")


MCP_ROUTE_CAPABILITY_RULES: Final[Mapping[tuple[str, str], MCPCapability]] = MappingProxyType(
    {
        ("GET", "/v1/mcp/management-capabilities"): MCPCapability.MCP_WORKSPACE_READ,
        ("GET", "/v1/mcp/management/capabilities"): MCPCapability.MCP_WORKSPACE_READ,
        ("GET", "/v1/mcp/server"): MCPCapability.MCP_INVENTORY_READ,
        ("GET", "/v1/mcp/server/{server_id}"): MCPCapability.MCP_INVENTORY_READ,
        ("GET", "/v1/mcp/server/health"): MCPCapability.MCP_HEALTH_READ,
        ("POST", "/v1/mcp/server/{server_id}/diagnostics"): MCPCapability.MCP_DIAGNOSTICS_RUN,
        ("POST", "/v1/mcp/server"): MCPCapability.MCP_REGISTRY_WRITE,
        ("PUT", "/v1/mcp/server"): MCPCapability.MCP_REGISTRY_WRITE,
        ("DELETE", "/v1/mcp/server/{server_id}"): MCPCapability.MCP_REGISTRY_WRITE,
        ("POST", "/v1/mcp/server/import"): MCPCapability.MCP_REGISTRY_WRITE,
        ("GET", "/v1/mcp/server/submissions"): MCPCapability.MCP_SUBMISSION_READ,
        ("PUT", "/v1/mcp/server/{server_id}/approve"): MCPCapability.MCP_SUBMISSION_DECIDE,
        ("PUT", "/v1/mcp/server/{server_id}/reject"): MCPCapability.MCP_SUBMISSION_DECIDE,
        ("GET", "/v1/mcp/toolset"): MCPCapability.MCP_TOOLSET_READ,
        ("GET", "/v1/mcp/toolset/{toolset_id}"): MCPCapability.MCP_TOOLSET_READ,
        ("GET", "/v1/mcp/audit"): MCPCapability.MCP_AUDIT_READ,
        ("GET", "/v1/mcp/audit/{event_id}"): MCPCapability.MCP_AUDIT_READ,
    }
)

SCOPED_MCP_SELF_BOOTSTRAP_ROUTES: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("GET", "/user/info"),
        ("GET", "/v2/user/info"),
        ("POST", "/logout"),
    }
)

DELEGATED_CREATE_ALLOWED_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "server_id",
        "server_name",
        "alias",
        "description",
        "url",
        "transport",
        "auth_type",
        "allowed_tools",
    }
)

DELEGATED_UPDATE_ALLOWED_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "server_id",
        "server_name",
        "alias",
        "description",
        "allowed_tools",
    }
)

DELEGATED_ALLOWED_TRANSPORTS: Final[frozenset[str]] = frozenset(
    {
        MCPTransport.http.value,
        MCPTransport.sse.value,
    }
)

DELEGATED_ALLOWED_AUTH_TYPES: Final[frozenset[str | None]] = frozenset(
    {
        None,
        "",
        MCPAuth.none.value,
    }
)


def _normalize_role(role: str | LitellmUserRoles | None) -> str | None:
    if role is None:
        return None
    if isinstance(role, LitellmUserRoles):
        return role.value
    stripped: Final = str(role).strip()
    return stripped or None


def _load_raw_mcp_rbac_setting(general_settings_override: Mapping[str, object] | None) -> object:
    if general_settings_override is not None:
        return general_settings_override.get("mcp_rbac")
    from litellm.proxy import proxy_server

    raw_general: Final[object] = getattr(proxy_server, "general_settings", {})
    settings_map: Final[Mapping[str, object]] = (
        _STRING_OBJECT_MAP_ADAPTER.validate_python(raw_general) if isinstance(raw_general, Mapping) else {}
    )
    return settings_map.get("mcp_rbac")


def get_mcp_rbac_settings(general_settings_override: Mapping[str, object] | None = None) -> MCPRBACSettings:
    raw_settings: Final[object] = _load_raw_mcp_rbac_setting(general_settings_override)

    if raw_settings is None:
        return MCPRBACSettings()
    if isinstance(raw_settings, MCPRBACSettings):
        return raw_settings
    if isinstance(raw_settings, Mapping):
        return MCPRBACSettings.model_validate(raw_settings)
    raise ValueError("general_settings.mcp_rbac must be a mapping")


def is_scoped_mcp_role(
    role: str | LitellmUserRoles | None,
    *,
    settings: MCPRBACSettings | None = None,
) -> bool:
    normalized: Final = _normalize_role(role)
    if normalized is None:
        return False
    if normalized in LEGACY_BUILTIN_ROLES:
        return False
    if normalized in BUILTIN_SCOPED_MCP_ROLES:
        return True
    resolved: Final = settings if settings is not None else get_mcp_rbac_settings()
    if normalized in resolved.custom_roles:
        return True
    return True


def is_valid_assignable_mcp_role(
    role: str | LitellmUserRoles | None,
    *,
    settings: MCPRBACSettings | None = None,
) -> bool:
    normalized: Final = _normalize_role(role)
    if normalized is None:
        return False
    resolved: Final = settings if settings is not None else get_mcp_rbac_settings()
    if not resolved.enabled:
        return False
    return normalized in BUILTIN_SCOPED_MCP_ROLES or normalized in resolved.custom_roles


def get_assignable_mcp_roles(
    *,
    settings: MCPRBACSettings | None = None,
) -> Mapping[str, Mapping[str, str]]:
    resolved: Final = settings if settings is not None else get_mcp_rbac_settings()
    if not resolved.enabled:
        return {}
    builtin_entries: Final = {
        role.value: {
            "description": role.description,
            "ui_label": role.ui_label,
        }
        for role in (
            LitellmUserRoles.MCP_ADMIN,
            LitellmUserRoles.MCP_OPERATOR,
            LitellmUserRoles.MCP_SECURITY_REVIEWER,
            LitellmUserRoles.MCP_AUDITOR,
        )
    }
    custom_entries: Final = {
        name: {
            "description": definition.description or f"Custom MCP role ({name})",
            "ui_label": definition.ui_label or name,
        }
        for name, definition in resolved.custom_roles.items()
    }
    return {**builtin_entries, **custom_entries}


def resolve_user_capabilities(
    user: UserAPIKeyAuth,
    *,
    settings: MCPRBACSettings | None = None,
) -> frozenset[MCPCapability]:
    role: Final = _normalize_role(user.user_role)
    if role is None:
        return frozenset()
    if role in LEGACY_BUILTIN_ROLES:
        return BUILTIN_ROLE_CAPABILITIES.get(role, frozenset())

    resolved: Final = settings if settings is not None else get_mcp_rbac_settings()
    if not resolved.enabled:
        return frozenset()
    if role in BUILTIN_SCOPED_MCP_ROLES:
        return BUILTIN_ROLE_CAPABILITIES.get(role, frozenset())
    custom_role: Final = resolved.custom_roles.get(role)
    if custom_role is not None:
        return custom_role.capabilities
    return frozenset()


def _coerce_capability(capability: MCPCapability | str) -> MCPCapability | None:
    if isinstance(capability, MCPCapability):
        return capability
    try:
        return MCPCapability(capability)
    except ValueError:
        return None


def has_capability(
    user: UserAPIKeyAuth,
    capability: MCPCapability | str,
    resource_id: str | None = None,
    *,
    settings: MCPRBACSettings | None = None,
) -> bool:
    cap: Final = _coerce_capability(capability)
    if cap is None:
        return False

    role: Final = _normalize_role(user.user_role)
    if role is None:
        return False

    resolved: Final = settings if settings is not None else get_mcp_rbac_settings()
    capabilities: Final = resolve_user_capabilities(user, settings=resolved)
    if cap not in capabilities:
        return False

    if resource_id is not None and role in resolved.custom_roles:
        allowed_resources: Final = resolved.custom_roles[role].allowed_resource_ids
        if allowed_resources is not None and resource_id not in allowed_resources:
            return False

    return True


def require_capability(
    user: UserAPIKeyAuth,
    capability: MCPCapability | str,
    resource_id: str | None = None,
    *,
    settings: MCPRBACSettings | None = None,
    detail: str | None = None,
) -> None:
    if has_capability(user, capability, resource_id=resource_id, settings=settings):
        return
    cap_name: Final = capability.value if isinstance(capability, MCPCapability) else str(capability)
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={"error": detail or f"Missing required MCP capability: {cap_name}"},
    )


def _normalize_route_template(route_template: str | None) -> str | None:
    if not route_template:
        return None
    stripped: Final = route_template.strip()
    if len(stripped) > 1 and stripped.endswith("/"):
        return stripped.rstrip("/")
    return stripped


def check_scoped_mcp_route_access(
    user: UserAPIKeyAuth,
    *,
    method: str,
    route_template: str | None,
    request_path: str,
    query_user_id: str | None = None,
    resource_id: str | None = None,
    settings: MCPRBACSettings | None = None,
) -> None:
    role: Final = _normalize_role(user.user_role)
    resolved: Final = settings if settings is not None else get_mcp_rbac_settings()
    if not is_scoped_mcp_role(role, settings=resolved):
        return

    if not resolved.enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Scoped MCP RBAC is disabled on this proxy."},
        )

    normalized_method: Final = method.upper()
    normalized_template: Final = _normalize_route_template(route_template)
    if normalized_template is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": f"Route {normalized_method} {request_path} is not permitted for scoped MCP role {role}."},
        )

    route_key: Final = (normalized_method, normalized_template)
    if route_key in SCOPED_MCP_SELF_BOOTSTRAP_ROUTES:
        if normalized_template in ("/user/info", "/v2/user/info") and query_user_id and query_user_id != user.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Scoped MCP identities may only read their own user info."},
            )
        return

    required_capability: Final = MCP_ROUTE_CAPABILITY_RULES.get(route_key)
    if required_capability is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": (
                    f"Route {normalized_method} {normalized_template} is not allowed for scoped MCP role {role}."
                )
            },
        )

    require_capability(
        user,
        required_capability,
        resource_id=resource_id,
        settings=resolved,
        detail=(
            f"Role {role} lacks capability {required_capability.value} "
            f"for {normalized_method} {normalized_template}."
        ),
    )


def sanitize_server_origin(url: str | None) -> str | None:
    if not url:
        return None
    parsed: Final = urlparse(url)
    if not parsed.scheme or not parsed.hostname:
        return None
    port_suffix: Final = f":{parsed.port}" if parsed.port is not None else ""
    return f"{parsed.scheme.lower()}://{parsed.hostname.lower()}{port_suffix}"


def _host_matches_pattern(hostname: str, pattern: str) -> bool:
    normalized_host: Final = hostname.lower()
    normalized_pattern: Final = pattern.lower().strip()
    if not normalized_pattern:
        return False

    if "://" in normalized_pattern:
        parsed_pattern: Final = urlparse(normalized_pattern)
        if not parsed_pattern.hostname:
            return False
        return normalized_host == parsed_pattern.hostname.lower()

    if normalized_pattern.startswith("*."):
        suffix: Final = normalized_pattern[1:]
        return normalized_host.endswith(suffix) and len(normalized_host) > len(suffix)

    if "/" in normalized_pattern:
        try:
            network: Final = ipaddress.ip_network(normalized_pattern, strict=False)
            addr: Final = ipaddress.ip_address(normalized_host)
        except ValueError:
            return False
        else:
            return addr in network

    return normalized_host == normalized_pattern


def _url_matches_origin_pattern(parsed_url: object, hostname: str, pattern: str) -> bool:
    if not isinstance(parsed_url, ParseResult):
        return False
    parsed_pat: Final = urlparse(pattern)
    if parsed_pat.scheme.lower() != parsed_url.scheme.lower():
        return False
    if parsed_pat.port is not None and parsed_pat.port != parsed_url.port:
        return False
    if not parsed_pat.hostname or hostname != parsed_pat.hostname.lower():
        return False
    return not parsed_pat.path or parsed_pat.path == "/" or parsed_url.path.startswith(parsed_pat.path)


def is_destination_allowed(url: str | None, allowed_destinations: tuple[str, ...]) -> bool:
    if not url or not allowed_destinations:
        return False
    parsed: Final = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None or not parsed.hostname:
        return False

    hostname: Final = parsed.hostname.lower()
    for pattern in allowed_destinations:
        stripped = pattern.strip()
        if not stripped:
            continue
        if "://" in stripped:
            if _url_matches_origin_pattern(parsed, hostname, stripped):
                return True
        elif _host_matches_pattern(hostname, stripped):
            return True
    return False


def validate_delegated_create_payload(
    payload: BaseModel,
    *,
    settings: MCPRBACSettings | None = None,
) -> None:
    resolved_settings: Final = settings or get_mcp_rbac_settings()
    raw_fields: Final = frozenset(payload.model_fields_set)
    disallowed_fields: Final = sorted(raw_fields - DELEGATED_CREATE_ALLOWED_FIELDS)
    if disallowed_fields:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": (
                    "Delegated MCP server creation does not allow fields: "
                    f"{', '.join(disallowed_fields)}"
                )
            },
        )
    raw_transport: Final = getattr(payload, "transport", None)
    transport: Final = raw_transport.value if isinstance(raw_transport, MCPTransport) else raw_transport
    if transport is not None and transport not in DELEGATED_ALLOWED_TRANSPORTS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": f"Delegated MCP server creation only allows HTTP/SSE transport, got {transport!r}."},
        )
    raw_auth: Final = getattr(payload, "auth_type", None)
    auth_type: Final = raw_auth.value if isinstance(raw_auth, MCPAuth) else raw_auth
    if auth_type not in DELEGATED_ALLOWED_AUTH_TYPES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Delegated MCP server creation does not allow privileged auth configuration."},
        )
    url: Final = getattr(payload, "url", None)
    if not is_destination_allowed(url if isinstance(url, str) else None, resolved_settings.allowed_destinations):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Server destination is not in the configured MCP destination allowlist."},
        )


def validate_delegated_server_eligibility(
    server: LiteLLM_MCPServerTable,
    *,
    settings: MCPRBACSettings | None = None,
) -> None:
    resolved_settings: Final = settings or get_mcp_rbac_settings()
    transport_val: Final = server.transport.value
    if transport_val not in DELEGATED_ALLOWED_TRANSPORTS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Server transport is outside the delegated MCP management boundary."},
        )
    auth_val: Final = server.auth_type.value if isinstance(server.auth_type, MCPAuth) else server.auth_type
    if auth_val not in DELEGATED_ALLOWED_AUTH_TYPES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Server auth configuration is outside the delegated MCP management boundary."},
        )
    if server.static_headers or server.credentials:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Credentialed MCP servers are outside the delegated MCP management boundary."},
        )
    if not is_destination_allowed(server.url, resolved_settings.allowed_destinations):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Server destination is outside the configured MCP destination allowlist."},
        )


def validate_delegated_update_payload(
    payload: BaseModel,
    *,
    fields_set: AbstractSet[str],
    existing: LiteLLM_MCPServerTable,
    settings: MCPRBACSettings | None = None,
) -> None:
    resolved_settings: Final = settings or get_mcp_rbac_settings()
    validate_delegated_server_eligibility(existing, settings=resolved_settings)

    raw_fields: Final = frozenset(fields_set)
    disallowed_fields: Final = sorted(raw_fields - DELEGATED_UPDATE_ALLOWED_FIELDS)
    if disallowed_fields:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": (
                    "Delegated MCP server update does not allow fields: "
                    f"{', '.join(disallowed_fields)}"
                )
            },
        )
    if "allowed_tools" in raw_fields:
        existing_tools: Final[tuple[str, ...]] = tuple(existing.allowed_tools)
        raw_new_tools: Final[object] = getattr(payload, "allowed_tools", None)
        if existing_tools:
            if not isinstance(raw_new_tools, list):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={"error": "Delegated MCP server update cannot remove an existing tool allowlist."},
                )
            new_tool_names: Final = {str(t) for t in _OBJECT_TUPLE_ADAPTER.validate_python(raw_new_tools)}
            expanded: Final = sorted(new_tool_names - set(existing_tools))
            if expanded:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={
                        "error": (
                            "Delegated MCP server update cannot widen allowed_tools with: "
                            f"{', '.join(expanded)}"
                        )
                    },
                )


def project_mcp_server_for_scoped_role(
    server: LiteLLM_MCPServerTable,
    *,
    include_config: bool,
) -> LiteLLM_MCPServerTable:
    base_data: Final[Mapping[str, object]] = {
        "server_id": server.server_id,
        "server_name": server.server_name,
        "alias": server.alias,
        "description": server.description,
        "transport": server.transport,
        "status": server.status,
        "last_health_check": server.last_health_check,
        "approval_status": server.approval_status,
        "created_at": server.created_at,
        "updated_at": server.updated_at,
        "created_by": server.created_by,
        "updated_by": server.updated_by,
        "available_on_public_internet": False,
        "allow_all_keys": False,
        "url": sanitize_server_origin(server.url) if include_config else None,
        "auth_type": server.auth_type if include_config else None,
        "allowed_tools": list(server.allowed_tools) if include_config else [],
    }
    return LiteLLM_MCPServerTable.model_validate(base_data)


def is_reviewable_submission(server: LiteLLM_MCPServerTable) -> bool:
    return (server.submitted_at is not None or server.submitted_by is not None) and server.approval_status in (
        MCPApprovalStatus.pending_review,
        MCPApprovalStatus.rejected,
    )


def assert_reviewable_submission(server: LiteLLM_MCPServerTable) -> None:
    if not is_reviewable_submission(server):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Scoped reviewers may only act on user-submitted pending or rejected MCP servers."},
        )


assert_delegated_server_eligible: Final = validate_delegated_server_eligibility
project_server_for_scoped_role: Final = project_mcp_server_for_scoped_role


class _DiagnosticsRateLimiter:
    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], deque[float]] = {}  # mutable-ok: in-memory sliding window rate limiter

    def check_and_record(
        self,
        *,
        caller_id: str,
        server_id: str,
        limit_per_minute: int,
        now: float | None = None,
    ) -> bool:
        current: Final = now if now is not None else time.monotonic()
        cutoff: Final = current - 60.0
        key: Final = (caller_id, server_id)
        bucket: Final = self._hits.setdefault(key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit_per_minute:
            return False
        bucket.append(current)
        return True

    def reset(self) -> None:
        self._hits.clear()


diagnostics_rate_limiter: Final = _DiagnosticsRateLimiter()


def check_diagnostics_rate_limit(
    actor_id: str,
    server_id: str = "*",
    *,
    settings: MCPRBACSettings | None = None,
) -> None:
    resolved: Final = settings or get_mcp_rbac_settings()
    allowed: Final = diagnostics_rate_limiter.check_and_record(
        caller_id=actor_id,
        server_id=server_id,
        limit_per_minute=resolved.diagnostics_rate_limit_per_minute,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={"error": "MCP diagnostics rate limit exceeded. Try again later."},
        )


def reset_diagnostics_rate_limit_state() -> None:
    diagnostics_rate_limiter.reset()
