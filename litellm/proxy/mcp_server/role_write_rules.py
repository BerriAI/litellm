"""What a role must hold to change an MCP server. Anything not listed here needs a proxy admin. No I/O."""

import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import MCPApprovalStatus, NewMCPServerRequest
from litellm.proxy.management.roles.permissions import Needs, NeedsPermissions, NeedsProxyAdmin, Permission
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import resolve_configured_oauth2_flow

ServerSettings: TypeAlias = LiteLLM_MCPServerTable | NewMCPServerRequest

_LIMITS: Final = frozenset({"rpm", "max_concurrent_requests"})
_METADATA: Final = frozenset({"description", "tool_name_to_description"})
# A role is shown each of these in full, so changing one writes over nothing it cannot see.
_CONNECTION: Final = frozenset(
    {
        "allowed_tools",
        "instructions",
        "timeout",
        "forward_client_meta",
        "events",
        "byok_description",
        "byok_api_key_help_url",
        "source_url",
    }
)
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
# The endpoint overwrites these whatever the caller sends.
SERVER_MANAGED: Final = frozenset({"server_id", "approval_status", "submitted_by", "submitted_at"})

EDIT_PERMISSION: Final[Mapping[str, Permission]] = MappingProxyType(
    {
        **dict.fromkeys(_LIMITS, Permission.MCP_SERVER_LIMITS_UPDATE),
        **dict.fromkeys(_METADATA, Permission.MCP_SERVER_METADATA_UPDATE),
        **dict.fromkeys(_CONNECTION, Permission.MCP_SERVER_CONNECTION_UPDATE),
    }
)
_TEXT_INFO: Final = ("server_name", "description", "logo_url")  # the server lists expect text in these
INFO_PERMISSION: Final[Mapping[str, Permission]] = MappingProxyType(
    {
        **dict.fromkeys(_TEXT_INFO, Permission.MCP_SERVER_METADATA_UPDATE),
        **dict.fromkeys(("protocol_version", "tool_allowlist_enforced"), Permission.MCP_SERVER_CONNECTION_UPDATE),
    }
)


# What the gateway records about a server. Every other field is a setting.
_RECORD: Final = frozenset(
    {
        "server_id",
        "is_config",
        "created_at",
        "created_by",
        "updated_at",
        "updated_by",
        "teams",
        "status",
        "last_health_check",
        "health_check_error",
        "approval_status",
        "submitted_by",
        "submitted_at",
        "reviewed_at",
        "review_notes",
        "has_user_credential",
        "connected_app_reachable",
    }
)
# A submission that sets only these may be approved through a role. A field made editable later is not added by that.
_APPROVABLE: Final = frozenset(
    {
        "server_name",
        "alias",
        "description",
        "transport",
        "url",
        "auth_type",
        "credentials",
        "mcp_info",
        "allowed_tools",
        "tool_name_to_description",
        "instructions",
        "timeout",
        "rpm",
        "max_concurrent_requests",
        "forward_client_meta",
        "events",
        "byok_description",
        "byok_api_key_help_url",
        "source_url",
    }
)
_APPROVABLE_INFO: Final = frozenset(
    {"server_name", "description", "logo_url", "protocol_version", "tool_allowlist_enforced"}
)


def _settings_of(server: LiteLLM_MCPServerTable) -> frozenset[str]:
    return frozenset(
        name
        for name, field in LiteLLM_MCPServerTable.model_fields.items()
        if name not in _RECORD
        and getattr(server, name)
        and getattr(server, name) != field.get_default(call_default_factory=True)
    )


def _needs(names: frozenset[str], table: Mapping[str, Permission]) -> frozenset[Permission] | None:
    """None when a name is in no permission's list."""
    return frozenset(table[name] for name in names) if names <= table.keys() else None


def _number(written: str) -> float:
    """A browser writes 1.0 back as 1, so a whole float is read as its integer."""
    value: Final = float(written)
    return int(value) if value.is_integer() else value


def written_as(info: Mapping[str, object], key: str) -> str | None:
    """As saved, so that an absent key differs from null and ``0`` from ``false``."""
    if key not in info:
        return None
    return json.dumps(json.loads(json.dumps(info[key]), parse_float=_number), sort_keys=True)


def info_needs(keys: frozenset[str]) -> Needs:
    """What it takes to change these ``mcp_info`` keys."""
    needed: Final = _needs(keys, INFO_PERMISSION)
    return NeedsProxyAdmin() if needed is None else NeedsPermissions(needed)


def not_text(info: Mapping[str, object]) -> Sequence[str]:
    """The keys a role may change whose value the server lists could not show: they expect text."""
    return tuple(
        sorted(name for name in info.keys() & set(_TEXT_INFO) if not isinstance(info[name], (str, type(None))))
    )


def connects(fields: frozenset[str], changed: frozenset[str]) -> bool:
    """True when an edit of these fields and ``mcp_info`` keys changes a server's connection."""
    keys: Final = (INFO_PERMISSION.get(key) for key in changed)
    return bool(fields & _CONNECTION) or Permission.MCP_SERVER_CONNECTION_UPDATE in keys


def edit_needs(
    fields: frozenset[str],
    *,
    stored: LiteLLM_MCPServerTable,
    merged: LiteLLM_MCPServerTable,
    sent: frozenset[str] = frozenset(),
    has_accounts: bool = False,
) -> Needs | None:
    """What is left to ask for once the row is read, the names of ``fields`` having been judged already. A key of
    ``mcp_info`` counts when the save would change it.

    ``sent`` are the keys that differ from what the caller read. Those count even if they match what is
    stored, so that the answer does not tell whether a guess was right.
    """
    before: Final = stored.mcp_info or {}
    after: Final = merged.mcp_info or {}
    changed: Final = sent | {
        key for key in before.keys() | after.keys() if written_as(before, key) != written_as(after, key)
    }
    # A server with accounts, or that acts with the gateway's own power, so no role says which of its tools run or how.
    if connects(fields, changed) and (has_accounts or gateway_only(stored)):
        return NeedsProxyAdmin()
    return info_needs(changed) if changed else None


_REMOTE: Final = frozenset({MCPTransport.http, MCPTransport.sse})
# Each call carries the token its caller sent.
_SENDS_CALLERS_TOKEN: Final = frozenset({MCPAuth.true_passthrough, MCPAuth.oauth_delegate})
_AUTH_TYPES: Final = _SENDS_CALLERS_TOKEN | {
    None,
    MCPAuth.none,
    MCPAuth.api_key,
    MCPAuth.bearer_token,
    MCPAuth.basic,
    MCPAuth.authorization,
    MCPAuth.token,
    MCPAuth.oauth2,
}


def _sets_admin_only(server: ServerSettings) -> bool:
    nested: Final = server.credentials or {}
    return any(getattr(server, name, None) or nested.get(name) is not None for name in PROXY_ADMIN_ONLY)


def _signs_in_as_the_gateway(server: ServerSettings) -> bool:
    """Also true for a server saved without a flow, which the gateway reads from the other settings."""
    credentials: Final = server.credentials or {}
    client_id: Final = credentials.get("client_id")
    client_secret: Final = credentials.get("client_secret")
    flow: Final = resolve_configured_oauth2_flow(
        auth_type=server.auth_type,
        oauth2_flow=server.oauth2_flow,
        token_url=server.token_url,
        authorization_url=server.authorization_url,
        client_id=client_id if isinstance(client_id, str) else None,
        client_secret=client_secret if isinstance(client_secret, str) else None,
    )
    return flow == "client_credentials"


def gateway_only(server: ServerSettings) -> bool:
    """True when a server acts with the gateway's own power, so no role may change its connection."""
    return (
        server.transport not in _REMOTE
        or server.auth_type not in _AUTH_TYPES
        or _signs_in_as_the_gateway(server)
        or _sets_admin_only(server)
    )


def role_may_approve(submitted: LiteLLM_MCPServerTable, shown: LiteLLM_MCPServerTable) -> bool:
    """``shown`` is what the reviewer gets. Every setting and ``mcp_info`` key that is set must be in it unchanged,
    except ``credentials``: the submitter's own, which goes only to the address the reviewer is shown.
    """
    settings: Final = _settings_of(submitted)
    info: Final = {key: value for key, value in (submitted.mcp_info or {}).items() if value is not None}
    shown_info: Final = shown.mcp_info or {}
    credentials: Final = frozenset(key for key, value in (submitted.credentials or {}).items() if value is not None)
    return (
        submitted.transport in _REMOTE
        and submitted.auth_type in _AUTH_TYPES - _SENDS_CALLERS_TOKEN
        and settings <= _APPROVABLE
        and info.keys() <= _APPROVABLE_INFO
        and credentials <= {"auth_value"}
        and all(getattr(shown, name) == getattr(submitted, name) for name in settings - {"credentials", "mcp_info"})
        and all(key in shown_info and shown_info[key] == value for key, value in info.items())
    )


def in_service(approval_status: str | None) -> bool:
    return approval_status in (None, "approved", MCPApprovalStatus.active)


def beyond_any_role(server: NewMCPServerRequest) -> bool:
    """Whether a new server acts with the gateway's own power or passes on a caller's headers."""
    token_header: Final = str((server.credentials or {}).get("upstream_token_header") or "")
    return (
        gateway_only(server)
        or server.auth_type in _SENDS_CALLERS_TOKEN
        or bool(
            server.delegate_auth_to_upstream
            or server.extra_headers
            or server.tool_name_to_display_name
            or server.authorization_servers
        )
        # A Host header can route a call to another site behind the same address.
        or any(name.strip().lower() == "host" for name in (*(server.static_headers or {}), token_header))
    )


def add_needs(server: NewMCPServerRequest) -> Needs:
    """What adding ``server`` asks for. No role adds one that keys reach without being granted it."""
    reaches: Final = server.mcp_access_groups or server.allow_all_keys or server.oauth_passthrough
    info: Final = server.mcp_info or {}
    set_info: Final = frozenset(key for key, value in info.items() if value is not None)
    # An import from the catalog titles the server with ``display_name``.
    titled: Final = isinstance(info.get("display_name"), (str, type(None)))
    settable: Final = set_info <= INFO_PERMISSION.keys() | {"display_name"} and titled
    if reaches or beyond_any_role(server) or not settable:
        return NeedsProxyAdmin()
    return NeedsPermissions(frozenset({Permission.MCP_SERVER_CREATE}))
