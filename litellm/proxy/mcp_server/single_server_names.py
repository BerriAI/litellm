"""On a single-server endpoint, clients use the server's own names and the gateway keeps its prefixed ones."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from pydantic import TypeAdapter
from starlette.requests import Request
from starlette.types import Scope

from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.proxy.mcp_server.tool_search import VIRTUAL_TOOL_NAMES
from litellm.proxy.mcp_server.utils import (
    add_server_prefix_to_name,
    get_server_prefix,
    server_answers_to,
    string_field,
)
from litellm.types.mcp_server.mcp_server_manager import MCPServer

_LISTED_UNDER: Final[Mapping[str, str]] = MappingProxyType(
    {
        "tools/list": "tools",
        "prompts/list": "prompts",
        "resources/list": "resources",
        "resources/templates/list": "resourceTemplates",
    }
)
_LISTING: Final = TypeAdapter(dict[str, object])
_LISTED_ITEMS: Final = TypeAdapter(list[dict[str, object]])


@dataclass(frozen=True, slots=True)
class HiddenPrefix:
    """A server prefix the gateway uses and the client never sees, except on a taken name.

    A name is taken when it is one of ``exempt_names``, behind any number of prefixes. It reads the same on both
    sides, so a tool whose short name is taken keeps its prefix.
    """

    prefix: str
    exempt_names: frozenset[str]

    def add_to(self, name: str) -> str:
        return name if self._is_taken(name) else self.prefix + name

    def strip_from(self, name: str) -> str:
        return name if self._is_taken(name) else name.removeprefix(self.prefix)

    def _is_taken(self, name: str) -> bool:
        return any(
            name == self.prefix * ((len(name) - len(exempt)) // len(self.prefix)) + exempt
            for exempt in self.exempt_names
        )


def _can_mean_another_server(name: str, server: MCPServer, registry: Iterable[MCPServer]) -> bool:
    return any(
        other.server_id != server.server_id and (server_answers_to(other, name) or name in (other.access_groups or ()))
        for other in registry
    )


def hidden_prefix(scope: Scope, method: str) -> HiddenPrefix | None:
    """The prefix to hide from this request, or None. Only ``tools/*`` has names exempt from it.

    It stays when the name in the path can also mean another server, as that server's own name or access group.
    """
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.proxy_server import general_settings_view

    if general_settings_view().get("mcp_remove_single_server_prefix") is not True:
        return None
    path: Final = string_field(scope, "path") or ""
    names: Final = MCPRequestHandler.extract_target_server_names_from_path(path)
    # ``/<name>,/mcp`` reaches here rewritten without its comma
    if len(names) != 1 or "," in path or "," in scope.get("_original_path", ""):
        return None
    server: Final = global_mcp_server_manager.get_mcp_server_by_identifier(names[0])
    if server is None or _can_mean_another_server(names[0], server, global_mcp_server_manager.get_registry().values()):
        return None
    display_names: Final = (server.tool_name_to_display_name or {}).values()
    return HiddenPrefix(
        prefix=add_server_prefix_to_name("", get_server_prefix(server)),
        exempt_names=VIRTUAL_TOOL_NAMES.union(display_names) if method.startswith("tools/") else frozenset(),
    )


async def hide_server_prefix(ctx: ServerRequestContext[object, Request], call_next: CallNext) -> HandlerResult:
    hidden: Final = None if ctx.request is None else hidden_prefix(ctx.request.scope, ctx.method)
    if hidden is None:
        return await call_next(ctx)
    if ctx.method in ("tools/call", "prompts/get"):
        name: Final = string_field(ctx.params, "name")
        params: Final = ctx.params if name is None else {**(ctx.params or {}), "name": hidden.add_to(name)}
        return await call_next(replace(ctx, params=params))
    result: Final = await call_next(ctx)
    if ctx.method not in _LISTED_UNDER:
        return result
    key: Final = _LISTED_UNDER[ctx.method]
    listing: Final = _LISTING.validate_python(result)
    items: Final = _LISTED_ITEMS.validate_python(listing[key])
    return {**listing, key: [{**item, "name": hidden.strip_from(str(item["name"]))} for item in items]}
