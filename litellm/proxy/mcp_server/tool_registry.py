import asyncio
import json
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.proxy.types_utils.utils import get_instance_fn
from litellm.types.mcp_server.tool_registry import MCPTool

if TYPE_CHECKING:
    from mcp.types import Tool as MCPToolSDKTool
else:
    try:
        from mcp.types import Tool as MCPToolSDKTool
    except ImportError:
        MCPToolSDKTool = None

_RESOLVED_INSTANCE: Final = TypeAdapter(object)


class MCPToolRegistry:
    """
    A registry for managing MCP tools
    """

    def __init__(self):
        # Registry to store all registered tools
        self.published_tools: dict[str, MCPTool] = {}  # mutable-ok: register_tool writes entries through .tools
        self._catalog_tools: ContextVar[tuple[dict[str, MCPTool], asyncio.Event] | None] = ContextVar(
            "mcp_catalog_tools", default=None
        )

    @property
    def tools(self) -> dict[str, MCPTool]:  # mutable-ok: register_tool mutates the returned mapping
        scoped: Final = self._catalog_tools.get()
        return scoped[0] if scoped is not None and not scoped[1].is_set() else self.published_tools

    @tools.setter
    def tools(self, tools: dict[str, MCPTool]) -> None:  # mutable-ok: stored dict is mutated by register_tool
        self.published_tools = tools

    @contextmanager
    def catalog_scope(
        self, tools: Mapping[str, MCPTool]
    ) -> Generator[dict[str, MCPTool]]:  # mutable-ok: yields the mutable staged copy
        detached: Final = dict(tools)
        closed: Final = asyncio.Event()
        token: Final = self._catalog_tools.set((detached, closed))
        try:
            yield detached
        finally:
            closed.set()
            self._catalog_tools.reset(token)

    def register_tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, object],
        handler: object,
        *,
        server_id: str | None = None,
    ) -> None:
        """
        Register a new tool in the registry
        """
        self.tools[name] = MCPTool.model_validate(
            {
                "name": name,
                "description": description,
                "input_schema": input_schema,
                "handler": handler,
                "server_id": server_id,
            }
        )
        verbose_logger.debug("Registered tool: %s", name)

    def get_tool(self, name: str) -> MCPTool | None:
        """
        Get a tool from the registry by name
        """
        return self.tools.get(name)

    def list_tools(self, tool_prefix: str | None = None) -> list[MCPTool]:
        """
        List all registered tools
        """
        if tool_prefix:
            return [tool for tool in self.tools.values() if tool.name.startswith(tool_prefix)]
        return list(self.tools.values())

    def unregister_tools_with_prefix(self, prefix: str) -> int:
        """Remove tools whose registered name starts with ``prefix``.

        Used when an OpenAPI-backed MCP server leaves the runtime registry so
        stale tool handlers cannot be invoked after eviction.
        """
        if not prefix:
            return 0
        removed = 0
        for name in list(self.tools.keys()):
            if name.startswith(prefix):
                del self.tools[name]
                removed += 1
                verbose_logger.debug("Unregistered MCP tool %s", name)
        return removed

    def unregister_server_tools(self, server_id: str) -> None:
        names: Final = tuple(name for name, tool in self.tools.items() if tool.server_id == server_id)
        for name in names:
            del self.tools[name]

    def convert_tools_to_mcp_sdk_tool_type(self, tools: list[MCPTool]) -> list["MCPToolSDKTool"]:
        if MCPToolSDKTool is None:
            raise ImportError("MCP SDK is not installed. Please install it with: pip install 'litellm[proxy]'")
        return [
            MCPToolSDKTool(
                name=tool.name,
                description=tool.description,
                inputSchema=tool.input_schema,
            )
            for tool in tools
        ]

    def load_tools_from_config(
        self,
        mcp_tools_config: dict[str, object] | None = None,
        config_file_path: str | None = None,
    ) -> None:
        """
        Load and register tools from the proxy config

        Args:
            mcp_tools_config: The mcp_tools config from the proxy config
            config_file_path: Path to the operator's config.yaml. Threaded
                through to ``get_instance_fn`` so an ``s3://``/``gcs://``
                ``handler`` declared in the YAML resolves; callers from a
                non-YAML path must leave this ``None`` so the runtime gate
                fires.
        """
        if mcp_tools_config is None:
            raise ValueError("mcp_tools_config is required, please set `mcp_tools` in your proxy config")

        for tool_config in mcp_tools_config:
            if not isinstance(tool_config, dict):
                raise ValueError("mcp_tools_config must be a list of dictionaries")

            name = tool_config.get("name")
            description = tool_config.get("description")
            input_schema = tool_config.get("input_schema", {})
            handler_name = tool_config.get("handler")

            if not all([name, description, handler_name]):
                continue

            # Try to resolve the handler
            # First check if it's a module path (e.g., "module.submodule.function")
            if handler_name is None:
                raise ValueError(f"handler is required for tool {name}")
            handler = _RESOLVED_INSTANCE.validate_python(get_instance_fn(handler_name, config_file_path))

            if handler is None:
                verbose_logger.warning("Warning: Could not find handler %s for tool %s", handler_name, name)
                continue

            # Register the tool
            if name is None:
                raise ValueError(f"name is required for tool {name}")
            if description is None:
                raise ValueError(f"description is required for tool {name}")

            self.register_tool(
                name=name,
                description=description,
                input_schema=input_schema,
                handler=handler,
            )
        verbose_logger.debug("all registered tools: %s", json.dumps(self.tools, indent=4, default=str))


global_mcp_tool_registry: Final = MCPToolRegistry()
