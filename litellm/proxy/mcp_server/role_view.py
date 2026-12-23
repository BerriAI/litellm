"""What a role shows of an MCP server. Every field is listed, and an unlisted one is hidden. No I/O."""

import re
from typing import Final
from urllib.parse import urlsplit

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy.management.roles.permissions import Permission

HIDDEN: Final = "[hidden]"

DISCOVERY: Final = frozenset(
    {
        "server_id",
        "is_config",
        "server_name",
        "alias",
        "description",
        "transport",
        "auth_type",
        "instructions",
        "created_at",
        "created_by",
        "updated_at",
        "updated_by",
        "teams",
        "mcp_access_groups",
        "allowed_tools",
        "tool_name_to_display_name",
        "tool_name_to_description",
        "status",
        "last_health_check",
        "oauth2_flow",
        "allow_all_keys",
        "available_on_public_internet",
        "delegate_auth_to_upstream",
        "oauth_passthrough",
        "dcr_bridge",
        "per_server_oauth_discovery",
        "forward_client_meta",
        "is_byok",
        "byok_description",
        "byok_api_key_help_url",
        "has_user_credential",
        "connected_app_reachable",
        "source_url",
        "timeout",
        "max_concurrent_requests",
        "rpm",
        "events",
        "approval_status",
        "submitted_by",
        "submitted_at",
        "reviewed_at",
        "review_notes",
    }
)
_ADDRESSES: Final = frozenset(
    {"url", "spec_path", "issuer", "authorization_url", "token_url", "registration_url", "token_exchange_endpoint"}
)
_CONFIG_AS_STORED: Final = frozenset({"extra_headers", "audience", "subject_token_type", "token_exchange_profile"})
_CONFIG_NAMES_ONLY: Final = frozenset({"static_headers", "env_vars"})
CONFIG: Final = _ADDRESSES | _CONFIG_AS_STORED | _CONFIG_NAMES_ONLY
REWRITTEN: Final = frozenset({"mcp_info", "health_check_error"})
NEVER: Final = frozenset({"credentials", "command", "args", "env", "pinned_tools", "oauth_identity_binding"})
_SHOWN_INFO: Final = frozenset(
    {
        "server_name",
        "description",
        "logo_url",
        "is_public",
        "is_public_explicit",
        "protocol_version",
        "mcp_server_cost_info",
        "tool_allowlist_enforced",
    }
)


_HOST: Final = re.compile(r"[\w.-]+|[0-9a-f:.]+")


def host_only(address: str | None) -> str | None:
    """Scheme, host and port. A path, query or user name can carry a key.

    A login holding an unescaped ``/``, ``?`` or ``#`` ends the host early, which leaves its ``@`` in a later part.
    """
    if not address:
        return address
    try:
        parts: Final = urlsplit(address)
        port: Final = f":{parts.port}" if parts.port else ""
    except ValueError:
        return HIDDEN
    name: Final = parts.hostname or ""
    if not parts.scheme or not _HOST.fullmatch(name) or "@" in f"{parts.path}{parts.query}{parts.fragment}":
        return HIDDEN
    host: Final = f"[{name}]" if ":" in name else name
    return f"{parts.scheme}://{host}{port}"


def _config_value(server: LiteLLM_MCPServerTable, name: str) -> object:
    if name in _ADDRESSES:
        return host_only(getattr(server, name))
    if name == "static_headers":
        return None if server.static_headers is None else dict.fromkeys(server.static_headers, HIDDEN)
    if name == "env_vars":
        return (
            None
            if server.env_vars is None
            else [variable.model_copy(update={"value": HIDDEN}) for variable in server.env_vars]
        )
    return getattr(server, name)


def server_for_role(server: LiteLLM_MCPServerTable, held: frozenset[Permission]) -> LiteLLM_MCPServerTable:
    config: Final = CONFIG if Permission.MCP_SERVER_CONFIG_READ in held else frozenset[str]()
    info: Final = {key: value for key, value in (server.mcp_info or {}).items() if key in _SHOWN_INFO}
    return LiteLLM_MCPServerTable.model_validate(
        {
            **{name: getattr(server, name) for name in DISCOVERY},
            **{name: _config_value(server, name) for name in config},
            "mcp_info": info,
        }
    )
