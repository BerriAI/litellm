from collections.abc import Mapping
from typing import Final

from litellm.types.mcp_server.mcp_server_manager import MCPServer


def tool_call_scope(server: MCPServer, tool_name: str | None) -> Mapping[str, object]:
    limits: Final = server.tool_call_rate_limits
    if limits is None or tool_name is None:
        return {}
    return {
        "tool_call": {
            "tool": tool_name,
            "per_tool_rpm": (limits.per_tool_rpm or {}).get(tool_name),
            "per_user_rpm": limits.per_user_rpm,
            "per_team_rpm": limits.per_team_rpm,
        }
    }
