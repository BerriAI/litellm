from collections.abc import Mapping
from typing import Final

from litellm.proxy.mcp_server.utils import openapi_tool_name
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _per_tool_rpm(limits: Mapping[str, int] | None, tool_name: str, *, is_openapi: bool) -> int | None:
    if not limits:
        return None
    if tool_name in limits or not is_openapi:
        return limits.get(tool_name)
    return next((rpm for name, rpm in limits.items() if openapi_tool_name(name) == tool_name), None)


def tool_call_scope(server: MCPServer, tool_name: str | None) -> Mapping[str, object]:
    limits: Final = server.tool_call_rate_limits
    if limits is None or tool_name is None:
        return {}
    return {
        "tool_call": {
            "tool": tool_name,
            "per_tool_rpm": _per_tool_rpm(limits.per_tool_rpm, tool_name, is_openapi=bool(server.spec_path)),
            "per_user_rpm": limits.per_user_rpm,
            "per_team_rpm": limits.per_team_rpm,
        }
    }
