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
from litellm.proxy.mcp_server.oauth_utils import configured_proxy_base_url, get_cimd_client_id
from litellm.types.mcp import MCPAuth, MCPAuthType, MCPTokenEndpointAuthMethod
from litellm.types.mcp_server.mcp_server_manager import MCPServer

_CATALOG_PATH: Final = Path(__file__).resolve().parents[1] / "mcp_registry.json"


class CatalogOAuthClient(TypedDict):
    vendor: ReadOnly[str]
    vendor_name: ReadOnly[str]
    callback_pattern: ReadOnly[NotRequired[str]]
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


class MCPCatalog(TypedDict):
    servers: ReadOnly[Sequence[CatalogPreset]]


@functools.lru_cache(maxsize=1)
def load_mcp_catalog() -> MCPCatalog:
    try:
        catalog: Final[MCPCatalog] = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        verbose_proxy_logger.warning("Failed to load MCP registry from %s: %s", _CATALOG_PATH, e)
        return {"servers": ()}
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


def one_click_refusal(preset: CatalogPreset) -> str | None:
    """Why this entry can only be added with the server form, or None when its name is enough."""
    if not preset.get("url") or preset.get("self_hosted"):
        return "This server needs a URL. Add it with the MCP server form."
    if preset["transport"] != "http":
        return f"This server uses {preset['transport']}. Add it with the MCP server form."
    if preset.get("localhost_only"):
        return "This vendor allows sign-in only from a gateway on localhost. Add it with the MCP server form."
    return None


@functools.lru_cache(maxsize=1)
def _client_entry_by_url() -> Mapping[str | None, str]:
    return MappingProxyType(
        {
            mcp_url_key(preset.get("url")): preset["name"]
            for preset in load_mcp_catalog()["servers"]
            if preset.get("oauth_client")
        }
    )


def registers_its_own_client(preset: CatalogPreset) -> bool:
    return preset.get("auth_type") == MCPAuth.oauth2 and not preset.get("oauth_client")


@functools.lru_cache(maxsize=1)
def _self_registering_urls() -> frozenset[str | None]:
    return frozenset(
        mcp_url_key(preset.get("url"))
        for preset in load_mcp_catalog()["servers"]
        if registers_its_own_client(preset) and one_click_refusal(preset) is None
    )


def _signs_in_at_the_vendor(server: MCPServer) -> bool:
    """Whether the gateway signs users in at the server's vendor, with a client it holds.

    An admin who set an OAuth endpoint by hand runs their own, and a CIMD vendor needs no client."""
    if not (server.is_gateway_managed_oauth2 and server.needs_user_oauth_token):
        return False
    endpoints: Final = (
        server.configured_authorization_url,
        server.configured_token_url,
        server.configured_registration_url,
    )
    if any(endpoints):
        return False
    return not get_cimd_client_id(server)


def awaits_client_registration(server: MCPServer) -> bool:
    """Whether this catalog server registers its own OAuth client and an admin can have it do so now.

    Without PROXY_BASE_URL the client would be bound to the admin's own address."""
    if server.client_id or configured_proxy_base_url() is None:
        return False
    return _signs_in_at_the_vendor(server) and mcp_url_key(server.url) in _self_registering_urls()


def _vendor_client_entry(server: MCPServer) -> str | None:
    """The catalog entry whose OAuth client the server has to be given by an admin, whether or not it has one.

    A registration endpoint the vendor advertises does not count, since some vendors advertise one and accept only
    partners on it. An admin who set the authorization server by hand may run one where such a client does exist."""
    if server.issuer_is_anchored or not _signs_in_at_the_vendor(server):
        return None
    return _client_entry_by_url().get(mcp_url_key(server.url))


def echoes_discovered_issuer(server: MCPServer | None, issuer: str | None) -> bool:
    """Whether a write hands back the issuer that discovery found on a server that takes an admin's client.

    Storing it would read as the admin choosing their own authorization server, and the server would stop being
    reported as waiting for a client."""
    return server is not None and bool(issuer) and server.issuer == issuer and _vendor_client_entry(server) is not None


def missing_client_detail(server: MCPServer | None) -> Mapping[str, str] | None:
    """What to say about a server whose OAuth client an admin still has to add, or None when LiteLLM can sign users in."""
    if server is None or server.client_id:
        return None
    entry: Final = _vendor_client_entry(server)
    if entry is None:
        return None
    name: Final = server.alias or server.server_name or server.name
    return MappingProxyType(
        {
            "error": "oauth_client_missing",
            "error_description": (
                f"{name} needs an OAuth client before anyone can sign in. "
                "Ask a LiteLLM admin to add a client ID for it."
            ),
            "catalog_name": entry,
        }
    )


def auth_method_for_new_client(
    server: MCPServer | None, submitted: Mapping[str, object]
) -> MCPTokenEndpointAuthMethod | None:
    """The catalog entry's way of sending a client that is being saved on a server with none, when neither names one.

    A server added by hand has nothing stored, and Zoom's and Docusign's entries ask for client_secret_basic,
    which a client saved without a secret cannot use."""
    missing: Final = missing_client_detail(server)
    if server is None or missing is None or server.token_endpoint_auth_method:
        return None
    if not submitted.get("client_id") or submitted.get("token_endpoint_auth_method"):
        return None
    method: Final[MCPTokenEndpointAuthMethod | None] = next(
        (
            preset["oauth_client"].get("token_endpoint_auth_method")
            for preset in load_mcp_catalog()["servers"]
            if preset["name"] == missing["catalog_name"] and "oauth_client" in preset
        ),
        None,
    )
    secret: Final = submitted.get("client_secret", server.client_secret)
    if method == "client_secret_basic" and not secret:
        return None
    return method
