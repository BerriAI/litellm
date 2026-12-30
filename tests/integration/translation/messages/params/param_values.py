from collections.abc import Mapping
from typing import Final

from pydantic import JsonValue

_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "name": "get_weather",
    "description": "Look up the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}
_GREETING_FORMAT: Final[Mapping[str, JsonValue]] = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {"greeting": {"type": "string"}},
        "required": ["greeting"],
        "additionalProperties": False,
    },
}

_MCP_SERVER: Final[JsonValue] = {"type": "url", "url": "https://mcp.example.com/sse", "name": "synthetic-mcp"}
_MCP_TOOLSET: Final[JsonValue] = {"type": "mcp_toolset", "mcp_server_name": "synthetic-mcp"}

MESSAGES_PARAMS: Final[Mapping[str, Mapping[str, JsonValue]]] = {
    "max_tokens": {"max_tokens": 64},
    "metadata": {"metadata": {"user_id": "synthetic-end-user"}},
    "stop_sequences": {"stop_sequences": ["END", "STOP"]},
    "system": {"system": "You are a terse assistant."},
    "temperature": {"temperature": 0.4},
    "top_p": {"top_p": 0.9},
    "top_k": {"top_k": 5},
    "thinking": {"thinking": {"type": "adaptive"}},
    "reasoning_effort": {"reasoning_effort": "low"},
    "output_config": {"output_config": {"effort": "low"}},
    "output_format": {"output_format": _GREETING_FORMAT},
    "tools": {"tools": [_WEATHER_TOOL]},
    "tool_choice": {"tools": [_WEATHER_TOOL], "tool_choice": {"type": "tool", "name": "get_weather"}},
    "mcp_servers": {
        "tools": [_MCP_TOOLSET],
        "mcp_servers": [_MCP_SERVER],
    },
    "container": {
        "tools": [{"type": "code_execution_20250825", "name": "code_execution"}],
        "container": "container_synthetic_01",
    },
    "context_management": {"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}},
    "compaction": {"compaction": {"type": "summarize"}},
    "cache_control": {"cache_control": {"type": "ephemeral"}},
    "service_tier": {"service_tier": "auto"},
    "speed": {"speed": "fast"},
    "inference_geo": {"inference_geo": "us"},
    "safeguards": {"safeguards": [{"type": "dangerous_tool_use"}]},
    "thread": {"thread": {"type": "create"}},
    "resumption": {"resumption": {"type": "enabled"}},
    "server_timeout_minutes": {"server_timeout_minutes": 15},
    "diagnostics": {"diagnostics": {"previous_message_id": None}},
}
