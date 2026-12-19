"""The shipped catalog of known MCP servers."""

import functools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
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
