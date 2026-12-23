"""The shipped catalog of known MCP servers, and the one rule that matches a stored server to it."""

import functools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.proxy.mcp_server.catalog_flag import mcp_catalog_enabled
from litellm.types.mcp import MCPAuthType, MCPTokenEndpointAuthMethod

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
    preview: ReadOnly[NotRequired[bool]]
    """Set on entries that are only served while the catalog switch is on."""


class MCPCatalog(TypedDict):
    servers: ReadOnly[Sequence[CatalogPreset]]


@functools.lru_cache(maxsize=2)
def _read_catalog(include_preview: bool) -> MCPCatalog:
    """A preview entry replaces the earlier entry of the same name and keeps its place."""
    try:
        catalog: Final[MCPCatalog] = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        verbose_proxy_logger.warning("Failed to load MCP registry from %s: %s", _CATALOG_PATH, e)
        return {"servers": ()}
    shown: Final = (entry for entry in catalog["servers"] if include_preview or not entry.get("preview"))
    return {"servers": tuple({entry["name"]: entry for entry in shown}.values())}


def load_mcp_catalog() -> MCPCatalog:
    return _read_catalog(mcp_catalog_enabled())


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
