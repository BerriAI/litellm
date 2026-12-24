import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Final

from pydantic import JsonValue, TypeAdapter

from .tools import ChatCompletionToolParam, ChatTool

if TYPE_CHECKING:
    from mcp import ClientSession

_ARGUMENTS: Final = TypeAdapter(Mapping[str, JsonValue])


class MCPAuthorizationRequired(RuntimeError):
    pass


def _tool_name(server: str, tool: str) -> str:
    raw: Final = f"{server}__{tool}"
    safe: Final = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    if safe == raw and len(safe) <= 64:
        return safe
    return f"{safe[:47]}_{sha256(raw.encode()).hexdigest()[:16]}"


@dataclass(frozen=True, slots=True)
class MCPTool:
    server: str
    native_name: str
    description: str
    input_schema: Mapping[str, object]
    call: Callable[[str, Mapping[str, JsonValue]], Awaitable[object]]
    server_id: str | None = None

    @property
    def name(self) -> str:
        return _tool_name(self.server, self.native_name)

    def definition(self) -> ChatCompletionToolParam:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": dict(self.input_schema)},
        }

    async def execute(self, arguments: str) -> str:
        from mcp.types import CallToolResult, TextContent

        result: Final = await self.call(self.native_name, _ARGUMENTS.validate_json(arguments))
        if not isinstance(result, CallToolResult) or result.is_error:
            raise RuntimeError("MCP tool did not return a successful result")
        return "\n".join(
            item.text if isinstance(item, TextContent) else f"[MCP {item.type} content]" for item in result.content
        )


@dataclass(frozen=True, slots=True)
class MCPToolset:
    server: str
    session: "ClientSession"

    async def _call(self, name: str, arguments: Mapping[str, JsonValue]) -> object:
        return await self.session.call_tool(name, dict(arguments))

    async def tools(self) -> Sequence[ChatTool]:
        from mcp.types import PaginatedRequestParams

        page = await self.session.list_tools()  # rebind-ok: further pages replace the previous page
        tools = tuple(page.tools)  # rebind-ok: accumulate paginated tool definitions
        seen = frozenset[str]()  # rebind-ok: detect repeated cursors
        while (cursor := page.next_cursor) is not None:
            if cursor in seen:
                raise ValueError("MCP catalog repeated a cursor")
            seen = seen | {cursor}
            page = await self.session.list_tools(params=PaginatedRequestParams(cursor=cursor))
            tools = (*tools, *page.tools)
        return tuple(MCPTool(self.server, t.name, t.description or "", t.input_schema, self._call) for t in tools)
