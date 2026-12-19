"""What a role shows of an MCP server. Every field is listed, and an unlisted one is hidden. No I/O."""

import re
from base64 import b64encode
from collections.abc import Iterable, Iterator, Mapping
from itertools import chain
from typing import Final
from urllib.parse import parse_qsl, quote, unquote, urlsplit

from pydantic import BaseModel

from litellm.models.mcp_server import LiteLLM_MCPServerTable, MCPEnvVarScope
from litellm.proxy._types import MCPApprovalStatus
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management.roles.untyped import is_list, is_mapping
from litellm.types.mcp import MCPAuth
from litellm.types.mcp_server.mcp_server_manager import MCPServer

HIDDEN: Final = "[hidden]"
_SHARED_AUTH: Final = frozenset(
    {
        None,
        MCPAuth.none,
        MCPAuth.api_key,
        MCPAuth.bearer_token,
        MCPAuth.basic,
        MCPAuth.authorization,
        MCPAuth.token,
    }
)
_MIN_SECRET_LENGTH: Final = 4
_ADDRESS: Final = re.compile(r"(?:http|ws)s?://[^\s\"'<>\\]+|\b(?:\d{1,3}\.){3}\d{1,3}\b", re.IGNORECASE)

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
_SECRETS: Final = (
    "credentials",
    "static_headers",
    "command",
    "env",
    "args",
    "authentication_token",
    "client_secret",
    "client_private_key",
    "id_jag_resource_client_secret",
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
)
NEVER: Final = frozenset({"credentials", "command", "args", "env", "pinned_tools", "oauth_identity_binding"})
_REVIEWED_IN_FULL: Final = frozenset({"url", "spec_path"})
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


def host_only(address: str | None) -> str | None:
    """Scheme, host and port. A path, query or user name can carry a key."""
    if not address:
        return address
    try:
        parts: Final = urlsplit(address)
        port: Final = f":{parts.port}" if parts.port else ""
    except ValueError:
        return HIDDEN
    if not parts.scheme or not parts.hostname:
        return HIDDEN
    host: Final = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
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


def info_for_role(info: Mapping[str, object] | None) -> Mapping[str, object]:
    return {key: value for key, value in (info or {}).items() if key in _SHOWN_INFO}


def server_for_role(server: LiteLLM_MCPServerTable, held: frozenset[Permission]) -> LiteLLM_MCPServerTable:
    config: Final = CONFIG if Permission.MCP_SERVER_CONFIG_READ in held else frozenset[str]()
    return LiteLLM_MCPServerTable.model_validate(
        {
            **{name: getattr(server, name) for name in DISCOVERY},
            **{name: _config_value(server, name) for name in config},
            "mcp_info": info_for_role(server.mcp_info),
            "health_check_error": hide_upstream_details(server.health_check_error, server),
        }
    )


def submission_for_role(server: LiteLLM_MCPServerTable) -> LiteLLM_MCPServerTable:
    """Reviewers judge the address, so it is shown whole until the submission is decided."""
    shown: Final = server_for_role(server, frozenset({Permission.MCP_SERVER_CONFIG_READ}))
    if server.approval_status != MCPApprovalStatus.pending_review:
        return shown
    return shown.model_copy(update={name: getattr(server, name) for name in _REVIEWED_IN_FULL})


def _widest(today: object, role: object) -> object:
    return role if today in (None, "", [], {}) else today


def union_of_views(today: LiteLLM_MCPServerTable, role: LiteLLM_MCPServerTable) -> LiteLLM_MCPServerTable:
    """Field by field, today's view wins wherever it shows something. A role never takes anything away."""
    return today.model_copy(
        update={
            name: _widest(getattr(today, name), getattr(role, name)) for name in LiteLLM_MCPServerTable.model_fields
        }
    )


def names_hidden_value(values: Iterable[object]) -> bool:
    return HIDDEN in chain.from_iterable(map(_strings, values))


def _address_secrets(address: object) -> Iterator[str]:
    if not isinstance(address, str):
        return
    try:
        parts: Final = urlsplit(address)
    except ValueError:
        return
    login: Final = (parts.username or "", parts.password or "")
    written: Final = (parts.hostname or "", *login, ":".join(login), parts.query, *parts.path.split("/"))
    yield from chain(written, map(unquote, written), (value for _, value in parse_qsl(parts.query)))


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif is_mapping(value):
        yield from chain.from_iterable(map(_strings, value.values()))
    elif is_list(value):
        yield from chain.from_iterable(map(_strings, value))


def _stored_secrets(server: BaseModel) -> frozenset[str]:
    stored: Final = server.model_dump(include={*_ADDRESSES, *_SECRETS, "env_vars"})
    addresses: Final = chain.from_iterable(_address_secrets(stored.get(name)) for name in _ADDRESSES)
    variables: Final = (variable.get("value") for variable in stored.get("env_vars") or ())
    values: Final = _strings([*(stored.get(name) for name in _SECRETS), *variables])
    # An error may quote the key of a "Bearer <key>" header alone, so each word counts too.
    parts: Final = chain.from_iterable((value, *value.split()) for value in chain(addresses, values))
    return frozenset(part for part in parts if len(part) >= _MIN_SECRET_LENGTH)


def shared_credential_version(server: MCPServer) -> str | None:
    """When the one credential every caller reaches this server with was last saved. None if callers use their own."""
    shared: Final = (
        server.auth_type in _SHARED_AUTH
        and not server.uses_auth_profile
        and not server.is_byok
        and not server.extra_headers
        and all(variable.get("scope") != MCPEnvVarScope.user.value for variable in server.env_vars or ())
    )
    return server.updated_at.isoformat() if shared and server.updated_at else None


def hide_upstream_details(text: str | None, server: BaseModel) -> str | None:
    """An upstream error without any address, and without anything stored for this server.

    Pass the running server where there is one: a database row holds its credential encrypted.
    """
    if not text:
        return text
    stored: Final = _stored_secrets(server)
    # Basic auth sends the stored "user:password" in base64.
    sent: Final = stored | {b64encode(secret.encode()).decode() for secret in stored}
    secrets: Final = sorted(sent | {quote(secret, safe="") for secret in sent}, key=len, reverse=True)
    without_addresses: Final = _ADDRESS.sub(HIDDEN, text)
    return re.sub("|".join(map(re.escape, secrets)), HIDDEN, without_addresses) if secrets else without_addresses
