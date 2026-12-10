"""MCP connections as an agent client sees them: a connection name, its tools, and its instructions."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Final

import httpx2
from mcp import ClientSession, types
from mcp.client.streamable_http import streamable_http_client
from mcp_usability.catalogs import SERVERS_BY_NAME, ToolSpec

from litellm.litellm_core_utils.tool_fields import truncate_tool_name


@dataclass(frozen=True)
class ClientTool:
    connection: str
    visible_name: str
    mcp_name: str
    tool: types.Tool
    upstream: tuple[str, ToolSpec] | None

    @property
    def truncated(self) -> bool:
        return self.visible_name != full_client_tool_name(self.connection, self.mcp_name)


@dataclass(frozen=True)
class Connection:
    name: str
    url: str
    session: ClientSession
    instructions: str | None
    tools: tuple[ClientTool, ...]


def full_client_tool_name(connection: str, tool_name: str) -> str:
    """Claude Code's mcp__<server>__<tool> name, before any length limit."""
    return "".join(char if char.isalnum() or char in "_-" else "_" for char in f"mcp__{connection}__{tool_name}")


def client_tool_name(connection: str, tool_name: str) -> str:
    """Name the model sees, cut to the provider limit the way LiteLLM's LLM gateway cuts it."""
    return truncate_tool_name(full_client_tool_name(connection, tool_name))


def _upstream_names(server: str, tool: ToolSpec) -> tuple[str, ...]:
    product, _, rest = tool.name.partition("_")
    return (tool.name, rest) if rest and product.lower() in server.lower().split("_") else (tool.name,)


def _names_match(mcp_name: str, name: str) -> bool:
    return mcp_name == name or mcp_name.endswith(name) and not mcp_name[: -len(name)][-1:].isalnum()


def match_upstream(mcp_name: str, server_hint: str | None) -> tuple[str, ToolSpec] | None:
    candidates: Final = [
        (server.name, tool)
        for server in SERVERS_BY_NAME.values()
        for tool in server.tools
        if any(_names_match(mcp_name, name) for name in _upstream_names(server.name, tool))
    ]
    if server_hint is not None:
        hinted = [candidate for candidate in candidates if candidate[0] == server_hint]
        if hinted:
            return max(hinted, key=lambda candidate: len(candidate[1].name))
    prefixed: Final = [candidate for candidate in candidates if mcp_name.startswith(candidate[0])]
    pool: Final = prefixed or candidates
    return max(pool, key=lambda candidate: len(candidate[1].name)) if pool else None


async def connect(
    stack: AsyncExitStack, name: str, url: str, headers: Mapping[str, str], server_hint: str | None
) -> Connection:
    http_client: Final = await stack.enter_async_context(
        httpx2.AsyncClient(headers=dict(headers), timeout=httpx2.Timeout(120))
    )
    read, write, *_ = await stack.enter_async_context(streamable_http_client(url, http_client=http_client))
    session: Final = await stack.enter_async_context(ClientSession(read, write))
    init: Final = await session.initialize()
    listed: Final = await session.list_tools()
    return Connection(
        name=name,
        url=url,
        session=session,
        instructions=init.instructions,
        tools=tuple(
            ClientTool(
                connection=name,
                visible_name=client_tool_name(name, tool.name),
                mcp_name=tool.name,
                tool=tool,
                upstream=match_upstream(tool.name, server_hint),
            )
            for tool in listed.tools
        ),
    )
