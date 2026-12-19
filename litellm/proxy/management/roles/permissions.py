"""What a role can contain, which roles ship with LiteLLM, and which routes a role can open. No I/O."""

from enum import Enum


class Permission(str, Enum):
    """One operation. A released name never changes meaning: new power is a new name."""

    MCP_SERVER_READ = "mcp.server.read"
    MCP_SERVER_CONFIG_READ = "mcp.server.config.read"
