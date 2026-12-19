"""What a role must hold to change an MCP server. Anything not listed here needs a proxy admin. No I/O."""

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Protocol

from litellm.proxy.management.roles.authorize import Needs, NeedsPermissions, NeedsProxyAdmin
from litellm.proxy.management.roles.permissions import Permission
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.proxy.auth.special_headers import SpecialHeaders

_LIMITS: Final = frozenset({"rpm", "max_concurrent_requests"})
_METADATA: Final = frozenset({"description", "tool_name_to_description"})
_CONNECTION: Final = frozenset(
    {
        "server_name",
        "alias",
        "url",
        "transport",
        "auth_type",
        "credentials",
        "static_headers",
        "extra_headers",
        "env_vars",
        "instructions",
        "allowed_tools",
        # A renamed tool can take the name of another server's tool, and its calls.
        "tool_name_to_display_name",
        "mcp_access_groups",
        "allow_all_keys",
        "available_on_public_internet",
        "issuer",
        "authorization_url",
        "token_url",
        "registration_url",
        "oauth2_flow",
        "audience",
        "delegate_auth_to_upstream",
        "oauth_passthrough",
        "dcr_bridge",
        "per_server_oauth_discovery",
        "preserve_explicit_oauth_settings",
        "forward_client_meta",
        "is_byok",
        "byok_description",
        "byok_api_key_help_url",
        "source_url",
        "timeout",
        "events",
    }
)
# The endpoint overwrites these whatever the caller sends.
SERVER_MANAGED: Final = frozenset({"server_id", "approval_status", "submitted_by", "submitted_at"})
# Runs a program or reads a file on the gateway, or hands out a gateway or caller identity.
PROXY_ADMIN_ONLY: Final = frozenset(
    {
        "command",
        "args",
        "env",
        "spec_path",
        "oauth_identity_binding",
        "token_exchange_endpoint",
        "token_exchange_profile",
        "subject_token_type",
    }
)

EDIT_PERMISSION: Final[Mapping[str, Permission]] = MappingProxyType(
    {
        **dict.fromkeys(_LIMITS, Permission.MCP_SERVER_LIMITS_UPDATE),
        **dict.fromkeys(_METADATA, Permission.MCP_SERVER_METADATA_UPDATE),
        **dict.fromkeys(_CONNECTION, Permission.MCP_SERVER_CONNECTION_UPDATE),
    }
)
INFO_PERMISSION: Final[Mapping[str, Permission]] = MappingProxyType(
    {
        **dict.fromkeys(("server_name", "description", "logo_url"), Permission.MCP_SERVER_METADATA_UPDATE),
        **dict.fromkeys(
            (
                "protocol_version",
                "resource_uri_match",
                "skip_tool_output_validation",
                "tool_allowlist_enforced",
                "tools_list_cache_ttl_seconds",
            ),
            Permission.MCP_SERVER_CONNECTION_UPDATE,
        ),
    }
)

_REMOTE: Final = frozenset({MCPTransport.http, MCPTransport.sse})
_ADMITS_WITHOUT_KEY: Final = frozenset({MCPAuth.true_passthrough, MCPAuth.oauth_delegate})
_AUTH_TYPES: Final = _ADMITS_WITHOUT_KEY | {
    None,
    MCPAuth.none,
    MCPAuth.api_key,
    MCPAuth.bearer_token,
    MCPAuth.basic,
    MCPAuth.authorization,
    MCPAuth.token,
    MCPAuth.oauth2,
}


class ServerSettings(Protocol):
    """The settings the rules read, shared by a request and a stored server."""

    @property
    def transport(self) -> str | None: ...
    @property
    def auth_type(self) -> str | None: ...
    @property
    def spec_path(self) -> str | None: ...
    @property
    def command(self) -> str | None: ...
    @property
    def args(self) -> Sequence[str]: ...
    @property
    def env(self) -> Mapping[str, str]: ...
    @property
    def extra_headers(self) -> Sequence[str] | None: ...
    @property
    def mcp_access_groups(self) -> Sequence[str]: ...
    @property
    def allow_all_keys(self) -> bool: ...
    @property
    def delegate_auth_to_upstream(self) -> bool: ...
    @property
    def oauth_passthrough(self) -> bool: ...
    @property
    def tool_name_to_display_name(self) -> Mapping[str, str] | None: ...
    @property
    def credentials(self) -> Mapping[str, object] | None: ...


def _forwards_a_key(server: ServerSettings, key_header: str | None) -> bool:
    key_headers: Final = SpecialHeaders.litellm_credential_header_names() | {"cookie", (key_header or "").lower()}
    return any(name.strip().lower() in key_headers for name in server.extra_headers or ())


def _sets_admin_only(server: ServerSettings) -> bool:
    nested: Final = server.credentials or {}
    # An update copies a nested value to its column even when it is empty.
    return any(getattr(server, name, None) or nested.get(name) is not None for name in PROXY_ADMIN_ONLY)


def gateway_only(server: ServerSettings, key_header: str | None) -> bool:
    """True when a server acts with the gateway's own power or a caller's LiteLLM key, so no role may manage it."""
    return (
        server.transport not in _REMOTE
        or server.auth_type not in _AUTH_TYPES
        or _sets_admin_only(server)
        or _forwards_a_key(server, key_header)
    )


def _reaches_other_callers(server: ServerSettings) -> bool:
    return bool(
        server.mcp_access_groups
        or server.allow_all_keys
        or server.delegate_auth_to_upstream
        or server.oauth_passthrough
        or server.auth_type in _ADMITS_WITHOUT_KEY
        or server.tool_name_to_display_name
    )


def add_needs(
    server: ServerSettings,
    info_keys: frozenset[str],
    *,
    permission: Permission,
    key_header: str | None,
) -> Needs:
    """For a server that starts working: created, imported, tested or approved."""
    if gateway_only(server, key_header) or not info_keys <= INFO_PERMISSION.keys():
        return NeedsProxyAdmin()
    if _reaches_other_callers(server):
        return NeedsPermissions(frozenset({permission, Permission.MCP_SERVER_CONNECTION_UPDATE}))
    return NeedsPermissions(frozenset({permission}))


def edit_needs(
    fields: frozenset[str],
    info_keys: frozenset[str],
    *,
    stored: ServerSettings,
    merged: ServerSettings,
    key_header: str | None,
) -> Needs:
    """``fields`` are the ones the caller sent, before normalization adds any. ``info_keys`` are inside mcp_info."""
    named: Final = fields - SERVER_MANAGED - {"mcp_info"}
    if not named <= EDIT_PERMISSION.keys() or not info_keys <= INFO_PERMISSION.keys():
        return NeedsProxyAdmin()
    needed: Final = frozenset(
        (*(EDIT_PERMISSION[name] for name in named), *(INFO_PERMISSION[key] for key in info_keys))
    )
    if not needed:
        return NeedsProxyAdmin()
    if Permission.MCP_SERVER_CONNECTION_UPDATE in needed and (
        gateway_only(stored, key_header) or gateway_only(merged, key_header)
    ):
        return NeedsProxyAdmin()
    return NeedsPermissions(needed)
