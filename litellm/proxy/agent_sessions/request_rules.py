"""What a session token may not send along: another login, a provider's key or address, or a way past its grant."""

from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.untyped import is_list, is_mapping
from litellm.proxy._types import hash_token
from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.auth.auth_utils import is_request_body_safe
from litellm.types.proxy.auth.special_headers import SpecialHeaders

_CALLER_SUPPLIED_FIELDS: Final = (
    "api_key",
    "user_config",
    "extra_headers",
    "headers",
    "litellm_credential_name",
    "vector_store_ids",
)
_NARROWING_MCP_HEADERS: Final = frozenset(("x-mcp-servers", "x-mcp-access-groups"))
_GEMINI_OUTSIDE_TOOLS: Final = ("fileSearch", "file_search", "retrieval", "mcpServers", "mcp_servers")
_GATEWAY_MCP_URL: Final = "litellm_proxy"

CALLER_SUPPLIED_PROVIDER: Final = SessionRefusal(
    "request_not_allowed", "An agent session can't send a provider key or address"
)


def supplied_by_caller(
    headers: Mapping[str, str], body: Mapping[str, object], route: str, key_hash: str | None, key_header: str | None
) -> SessionRefusal | None:
    header: Final = next(
        (
            name.lower()
            for name, value in headers.items()
            if _carries_credential(name.lower(), value, key_hash, key_header)
        ),
        None,
    )
    if header is not None:
        return SessionRefusal("request_not_allowed", f"An agent session can't send its own credential in {header}")
    field: Final = next((name for name in _CALLER_SUPPLIED_FIELDS if body.get(name) is not None), None)
    if field is not None:
        return SessionRefusal("request_not_allowed", f"An agent session can't send {field}")
    model: Final = body.get("model")
    try:
        is_request_body_safe(body, {}, None, model if isinstance(model, str) else "", route=route)
    except ValueError:
        return CALLER_SUPPLIED_PROVIDER
    if any(_any_reaches_outside_grant(body.get(name)) for name in ("tools", "mcp_servers")):
        return SessionRefusal("request_not_allowed", "An agent session can only use MCP servers through LiteLLM")
    return None


def _carries_credential(name: str, value: str, key_hash: str | None, key_header: str | None) -> bool:
    if name.startswith("x-mcp-"):
        return name not in _NARROWING_MCP_HEADERS
    if name not in SpecialHeaders.litellm_credential_header_names() and name != (key_header or "").lower():
        return False
    token: Final = value[len("bearer ") :] if value.lower().startswith("bearer ") else value
    return hash_token(token.strip()) != key_hash


def _any_reaches_outside_grant(sent: object) -> bool:
    """Gemini also takes one tool without a list around it."""
    if is_mapping(sent):
        return _reaches_outside_grant(sent)
    return is_list(sent) and any(map(_reaches_outside_grant, sent))


def _reaches_outside_grant(tool: object) -> bool:
    if not is_mapping(tool):
        return False
    kind: Final = tool.get("type")
    if kind == "file_search" or any(name in tool for name in _GEMINI_OUTSIDE_TOOLS):
        return True
    address: Final = tool.get("url") if kind == "url" else tool.get("server_url")
    return kind in ("mcp", "url") and not (isinstance(address, str) and address.startswith(_GATEWAY_MCP_URL))
