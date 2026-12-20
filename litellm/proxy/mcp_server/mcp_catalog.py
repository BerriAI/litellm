"""The shipped catalog of known MCP servers, and the one rule that matches a stored server to it."""

import functools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit, urlunsplit

from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.proxy.mcp_server.oauth_utils import get_cimd_client_id
from litellm.types.mcp import MCPAuthType, MCPTokenEndpointAuthMethod
from litellm.types.mcp_server.mcp_server_manager import MCPServer

_CATALOG_PATH: Final = Path(__file__).resolve().parents[1] / "mcp_registry.json"


class CatalogOAuthClient(TypedDict):
    vendor: ReadOnly[str]
    setup_url: ReadOnly[str]
    scopes: ReadOnly[Sequence[str]]
    token_endpoint_auth_method: ReadOnly[NotRequired[MCPTokenEndpointAuthMethod]]


class CatalogPreset(TypedDict):
    name: ReadOnly[str]
    title: ReadOnly[str]
    description: ReadOnly[str]
    category: ReadOnly[str]
    transport: ReadOnly[str]
    icon_url: ReadOnly[NotRequired[str]]
    url: ReadOnly[NotRequired[str]]
    auth_type: ReadOnly[NotRequired[MCPAuthType]]
    self_hosted: ReadOnly[NotRequired[bool]]
    localhost_only: ReadOnly[NotRequired[bool]]
    upstream_resource: ReadOnly[NotRequired[str]]
    oauth_client: ReadOnly[NotRequired[CatalogOAuthClient]]


class StdioLauncher(TypedDict):
    name: ReadOnly[str]
    command: ReadOnly[NotRequired[str]]
    args: ReadOnly[Sequence[str]]
    env_vars: ReadOnly[Sequence[Mapping[str, object]]]


class MCPCatalog(TypedDict):
    servers: ReadOnly[Sequence[CatalogPreset]]
    stdio_launchers: ReadOnly[NotRequired[Sequence[StdioLauncher]]]


@functools.lru_cache(maxsize=1)
def load_mcp_catalog() -> MCPCatalog:
    try:
        catalog: Final[MCPCatalog] = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        verbose_proxy_logger.warning("Failed to load MCP registry from %s: %s", _CATALOG_PATH, e)
        return {"servers": (), "stdio_launchers": ()}
    return catalog


def mcp_url_key(url: str | None) -> str | None:
    """Equal for two spellings of one MCP endpoint. The query stays, since some vendors select behavior with it."""
    if not url:
        return None
    try:
        parts: Final = urlsplit(url.strip())
        is_default_port: Final = (parts.scheme, parts.port) in (("http", 80), ("https", 443))
    except ValueError:
        return None
    host: Final = parts.netloc.lower().removesuffix(f":{parts.port}") if is_default_port else parts.netloc.lower()
    return urlunsplit((parts.scheme, host, parts.path.rstrip("/"), parts.query, ""))


@functools.lru_cache(maxsize=1)
def _client_vendor_by_url() -> Mapping[str | None, str]:
    return MappingProxyType(
        {
            mcp_url_key(preset.get("url")): oauth_client["vendor"]
            for preset in load_mcp_catalog()["servers"]
            if (oauth_client := preset.get("oauth_client"))
        }
    )


def missing_client_vendor(server: MCPServer | None) -> str | None:
    """The vendor whose OAuth client an admin still has to add, or None when LiteLLM can sign users in.

    A registration endpoint the vendor advertises does not count, since some vendors advertise one and accept only
    partners on it. Only catalog URLs on the vendor's own authorization server count. An admin who set the authorization
    server by hand may run one where a client named after the server really exists."""
    if server is None or server.client_id:
        return None
    if not (server.is_gateway_managed_oauth2 and server.needs_user_oauth_token):
        return None
    if (
        server.configured_authorization_url
        or server.configured_token_url
        or server.configured_registration_url
        or server.issuer_is_anchored
    ):
        return None
    if get_cimd_client_id(server):
        return None
    return _client_vendor_by_url().get(mcp_url_key(server.url))


def missing_client_detail(server: MCPServer) -> Mapping[str, str]:
    name: Final = server.alias or server.server_name or server.name
    return MappingProxyType(
        {
            "error": "oauth_client_missing",
            "error_description": (
                f"{name} needs an OAuth client before anyone can sign in. "
                "Ask a LiteLLM admin to add a client ID for it."
            ),
        }
    )
