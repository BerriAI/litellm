from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel

from litellm.proxy._types import UpdateMCPServerRequest
from litellm.proxy.config_versions import ConfigVersionDetail, rollback_snapshot
from litellm.types.mcp_server.mcp_server_manager import PinnedMCPTool, parse_pinned_tools

MCP_VERSION_FIELDS: Final = frozenset(
    {
        "server_name",
        "alias",
        "description",
        "instructions",
        "allowed_tools",
        "tool_name_to_display_name",
        "tool_name_to_description",
        "timeout",
        "rpm",
        "max_concurrent_requests",
    }
)
MCP_SNAPSHOT_FIELDS: Final = MCP_VERSION_FIELDS | {"pinned_tools"}


def mcp_config_snapshot(server: BaseModel) -> Mapping[str, object]:
    snapshot: Final = server.model_dump(include=set(MCP_SNAPSHOT_FIELDS), mode="json")
    tools: Final = parse_pinned_tools(snapshot.get("pinned_tools"))
    return {**snapshot, "pinned_tools": {name: tool.model_dump(mode="json") for name, tool in (tools or {}).items()}}


def mcp_rollback_payload(server_id: str, version: ConfigVersionDetail) -> UpdateMCPServerRequest:
    return UpdateMCPServerRequest.model_validate(
        {**{k: v for k, v in rollback_snapshot(version).items() if k in MCP_VERSION_FIELDS}, "server_id": server_id}
    )


def mcp_rollback_pinned_tools(version: ConfigVersionDetail) -> Mapping[str, PinnedMCPTool]:
    return parse_pinned_tools(rollback_snapshot(version).get("pinned_tools")) or {}
