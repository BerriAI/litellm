"""
MCP server table model.

Canonical definition for ``litellm_mcpservertable``. Re-exported from
``litellm.proxy._types`` for backwards compatibility.
"""

import enum
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Annotated, Final, Literal

from pydantic import Field, ValidationInfo, field_validator

from litellm.types.llms.base import LiteLLMPydanticObjectBase
from litellm.types.mcp import (
    MCPAuth,
    MCPAuthType,
    MCPCredentials,
    MCPTokenEndpointAuthMethod,
    MCPTransportType,
)
from litellm.types.mcp_server.mcp_server_manager import (
    JwtClaimPath,
    MCPAcceptedIssuers,
    MCPInfo,
    MCPOAuthIdentityBinding,
    MCPServerEventsConfig,
    PinnedMCPTool,
    parse_pinned_tools,
)


class MCPEnvVarScope(str, enum.Enum):
    """Scope for an MCP server environment variable.

    - ``global``: value is provided by the admin and used for all users.
    - ``user``: each user must provide their own value via the per-user
      env-var endpoint. The admin-supplied ``value`` is treated as a
      placeholder/hint and is not used at request time.
    """

    global_ = "global"
    user = "user"


class MCPEnvVar(LiteLLMPydanticObjectBase):
    """One environment variable for an MCP server.

    Variables can be interpolated into ``static_headers`` using ``${NAME}``
    syntax. ``scope=global`` values are stored on the server. ``scope=user``
    values are stored per-user in ``LiteLLM_MCPUserEnvVars`` and supplied by
    each user.
    """

    name: str
    value: str = ""
    scope: MCPEnvVarScope = MCPEnvVarScope.global_
    description: str | None = None


def _is_none(value: object) -> bool:
    return value is None


# An answer leaves an absent setting out, so it can be sent back as a request.
_ABSENT: Final[object] = Field(exclude_if=_is_none)


@dataclass(frozen=True, slots=True)
class ProfileView:
    """A named account as answers show it: never a secret or a client id."""

    id: str
    auth_type: MCPAuth
    oauth2_flow: Annotated[Literal["client_credentials"] | None, _ABSENT] = None
    token_url: Annotated[str | None, _ABSENT] = None
    scopes: Annotated[tuple[str, ...] | None, _ABSENT] = None
    token_endpoint_auth_method: Annotated[MCPTokenEndpointAuthMethod | None, _ABSENT] = None


class LiteLLM_MCPServerTable(LiteLLMPydanticObjectBase):
    """Represents a LiteLLM_MCPServerTable record"""

    server_id: str
    is_config: bool = Field(default=False, description="Whether this server is defined in config and is read-only.")
    server_name: str | None = None
    alias: str | None = None
    description: str | None = None
    url: str | None = None
    spec_path: str | None = None
    transport: MCPTransportType
    auth_type: MCPAuthType | None = None
    credentials: MCPCredentials | None = None
    instructions: str | None = None
    created_at: datetime | None = None
    created_by: str | None = None
    updated_at: datetime | None = None
    updated_by: str | None = None
    teams: list[dict[str, str | None]] = Field(default_factory=list)
    mcp_access_groups: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    tool_name_to_display_name: dict[str, str] | None = None
    tool_name_to_description: dict[str, str] | None = None
    pinned_tools: dict[str, PinnedMCPTool] | None = None
    extra_headers: list[str] = Field(default_factory=list)
    mcp_info: MCPInfo | None = None
    static_headers: dict[str, str] | None = None
    env_vars: list[MCPEnvVar] | None = None
    status: Literal["healthy", "reachable", "unhealthy", "unknown"] | None = Field(
        default="unknown",
        description="Health status: 'healthy', 'unhealthy', 'unknown', or 'reachable' (requires include_reachability=true; authentication and tools unchecked)",
    )
    last_health_check: datetime | None = None
    health_check_error: str | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    issuer: str | None = None
    authorization_url: str | None = None
    token_url: str | None = None
    registration_url: str | None = None
    oauth2_flow: Literal["client_credentials", "authorization_code"] | None = None
    # Token Exchange (OBO) fields — RFC 8693. ``audience`` is named for the RFC's
    # request parameter (token-exchange only); RFC 8707 resource indicators are a
    # separate concept named ``resource`` in the v2 egress types. A null
    # ``subject_token_type`` means DEFAULT_SUBJECT_TOKEN_TYPE (litellm.types.mcp),
    # applied at the egress build sites.
    token_exchange_endpoint: str | None = None
    audience: str | None = None
    subject_token_type: str | None = None
    token_exchange_profile: str | None = None
    allow_all_keys: bool = False
    available_on_public_internet: bool = True
    delegate_auth_to_upstream: bool = False
    oauth_passthrough: bool = False
    dcr_bridge: bool | None = None
    accepted_issuers: MCPAcceptedIssuers = ()
    accepted_audiences: tuple[str, ...] = ()
    accepted_scopes: tuple[str, ...] = ()
    required_scopes: tuple[str, ...] = ()
    scopes_jwt_field: JwtClaimPath = None
    per_server_oauth_discovery: bool = False
    oauth_identity_binding: MCPOAuthIdentityBinding | None = None
    forward_client_meta: bool = False
    is_byok: bool = False
    byok_description: list[str] = Field(default_factory=list)
    byok_api_key_help_url: str | None = None
    has_user_credential: bool | None = None
    connected_app_reachable: bool | None = None
    needs_oauth_client: str | None = Field(
        default=None,
        description="The catalog entry of a server whose OAuth client an admin still has to add. Admins only.",
    )
    can_add_to_toolset: bool | None = Field(
        default=None,
        description="Whether the caller's roles let them put a tool of this server in a toolset. "
        "Set only for a caller who changes toolsets through a role.",
        exclude_if=lambda value: value is None,
    )
    source_url: str | None = None
    timeout: float | None = None
    max_concurrent_requests: int | None = None
    rpm: int | None = None
    events: MCPServerEventsConfig | None = None
    approval_status: str | None = Field(
        default="active",
        description="Approval status: 'pending_review', 'active', 'rejected'",
    )
    submitted_by: str | None = None
    submitted_at: datetime | None = None
    reviewed_at: datetime | None = None
    review_notes: str | None = None
    # Attached to an admin's answer after the role check, never held by the registry.
    auth_profiles: tuple[ProfileView, ...] | Literal["unreadable"] | None = Field(default=None, exclude_if=_is_none)

    @field_validator("events", "oauth_identity_binding", mode="before")
    @classmethod
    def decode_stored_config(cls, value: object) -> object:
        return json.loads(value) if isinstance(value, str) and value else value

    @field_validator("accepted_issuers", mode="before")
    @classmethod
    def decode_stored_issuers(cls, value: object) -> object:
        return json.loads(value) if isinstance(value, str) and value else value or ()

    @field_validator("pinned_tools", mode="before")
    @classmethod
    def decode_stored_pinned_tools(cls, value: object) -> dict[str, PinnedMCPTool] | None:
        return parse_pinned_tools(value)

    @field_validator("static_headers", "env", mode="before")
    @classmethod
    def decode_stored_secret_map(cls, value: object, info: ValidationInfo) -> Mapping[str, str] | None:
        from litellm.proxy.common_utils.encrypt_decrypt_utils import decode_secret_map

        if value is None and info.field_name == "env":
            return MappingProxyType({})
        return decode_secret_map(value, key=info.field_name or "secret map")
