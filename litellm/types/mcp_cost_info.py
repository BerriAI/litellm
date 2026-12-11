from __future__ import annotations

from typing_extensions import TypedDict

class MCPServerCostInfo(TypedDict, total=False):
    default_cost_per_query: float | None
    """
    Default cost per query for the MCP server tool call
    """

    tool_name_to_cost_per_query: dict[str, float] | None
    """
    Granular, set a custom cost for each tool in the MCP server
    """

