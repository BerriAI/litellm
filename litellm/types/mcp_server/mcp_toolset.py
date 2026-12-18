from collections.abc import Mapping
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import TypedDict

from litellm.types.llms.base import LiteLLMBaseModel


class MCPToolsetTool(TypedDict):
    server_id: str
    tool_name: str


class MCPToolset(LiteLLMBaseModel):
    toolset_id: str
    toolset_name: str
    description: str | None = None
    tools: list[MCPToolsetTool] = Field(default=[])
    created_at: datetime | None = None
    created_by: str | None = None
    updated_at: datetime | None = None
    updated_by: str | None = None
    is_config: bool = False


class MCPToolsetConfig(BaseModel):
    """One ``mcp_toolsets`` entry in config.yaml. ``tools`` maps a config.yaml ``mcp_servers`` key to native tool
    names on that server."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    description: str | None = None
    toolset_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    tools: Mapping[str, tuple[str, ...]] = Field(default_factory=dict)


class NewMCPToolsetRequest(LiteLLMBaseModel):
    toolset_name: str
    description: str | None = None
    tools: list[MCPToolsetTool] = Field(default=[])


class UpdateMCPToolsetRequest(LiteLLMBaseModel):
    toolset_id: str
    toolset_name: str | None = None
    description: str | None = None
    tools: list[MCPToolsetTool] | None = None
