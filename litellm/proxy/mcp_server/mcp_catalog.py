"""The shipped catalog of known MCP servers."""

import functools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final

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
