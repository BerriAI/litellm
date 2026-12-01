from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from litellm.proxy.mcp_server.tool_search import MCP_PROXY_TOOL_NAMES, VIRTUAL_TOOL_NAMES

_SCHEMA_PROPERTIES: Final = TypeAdapter(Mapping[str, object])


class ToolFallback(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    server: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arg_map: Mapping[str, str] | None = None

    def map_arguments(self, arguments: Mapping[str, object]) -> Mapping[str, object]:
        if self.arg_map is None:
            return dict(arguments)
        return {target: arguments[source] for source, target in self.arg_map.items() if source in arguments}

    def virtual_input_schema(self, schema: Mapping[str, object]) -> Mapping[str, object]:
        if self.arg_map is None:
            return schema
        properties: Final = schema.get("properties")
        required: Final = schema.get("required")
        upstream_properties: Final[Mapping[str, object]] = (
            _SCHEMA_PROPERTIES.validate_python(properties) if isinstance(properties, dict) else {}
        )
        return {
            **schema,
            "properties": {
                source: upstream_properties[target]
                for source, target in self.arg_map.items()
                if target in upstream_properties
            },
            **(
                {"required": [source for source, target in self.arg_map.items() if target in required]}
                if isinstance(required, list)
                else {}
            ),
        }


@dataclass(frozen=True)
class VirtualToolCall:
    name: str
    arguments: Mapping[str, object]
    server_id: str
    candidate: ToolFallback


virtual_tool_call: Final = ContextVar[VirtualToolCall | None]("mcp_virtual_tool_call", default=None)
_CONFIG: Final = TypeAdapter(dict[str, tuple[ToolFallback, ...]])
_RESERVED_NAMES: Final = VIRTUAL_TOOL_NAMES | MCP_PROXY_TOOL_NAMES


def parse_tool_fallbacks(value: object) -> Mapping[str, tuple[ToolFallback, ...]]:
    if value is None:
        return {}
    groups: Final = _CONFIG.validate_python(value)
    for name, entries in groups.items():
        if not name or not entries or name in _RESERVED_NAMES:
            raise ValueError(f"Invalid MCP tool fallback group: {name!r}")
    return groups
