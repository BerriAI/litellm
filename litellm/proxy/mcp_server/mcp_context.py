"""
Shared ContextVars for the MCP server layer.

Lives in its own module to avoid circular imports between
mcp_server_manager.py and server.py.
"""

from contextvars import ContextVar
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from mcp.server.context import ServerRequestContext
    from starlette.requests import Request

# The SDK 1.x ``mcp.server.lowlevel.server.request_ctx`` ContextVar was removed in
# SDK 2, which hands each request handler a ``ServerRequestContext`` argument
# instead. The handlers set this var so downstream helpers (session auth caching,
# debug diagnostics, progress forwarding) can reach the same request-scoped state.
active_mcp_request_ctx_var: Final[ContextVar["ServerRequestContext | None"]] = ContextVar(
    "active_mcp_request_ctx", default=None
)

mcp_active_http_request: Final[ContextVar["Request | None"]] = ContextVar("_mcp_active_http_request", default=None)


def get_active_mcp_request_ctx() -> "ServerRequestContext | None":
    return active_mcp_request_ctx_var.get()


def get_active_mcp_http_request() -> "Request | None":
    from starlette.requests import Request  # noqa: PLC0415  # lazy import avoids startup overhead

    active_http: Final = mcp_active_http_request.get()
    if active_http is not None:
        return active_http
    ctx: Final = active_mcp_request_ctx_var.get()
    if ctx is None:
        return None
    req: Final[object] = getattr(ctx, "request", None) or getattr(
        getattr(ctx, "request_context", None), "request", None
    )
    return req if isinstance(req, Request) else None


# Set server-side in proxy_server.py route handlers when a request arrives via
# /toolset/{name}/mcp or the toolset fallback in dynamic_mcp_route.
# Never populated from client-supplied headers.
mcp_active_toolset_id: Final[ContextVar[str | None]] = ContextVar("_mcp_active_toolset_id", default=None)

_mcp_active_toolset_id: Final = mcp_active_toolset_id

# Per-request merged InitializeResult.instructions; set in MCP HTTP/SSE handlers.
mcp_gateway_initialize_instructions: Final[ContextVar[str | None]] = ContextVar(
    "_mcp_gateway_initialize_instructions", default=None
)

_mcp_gateway_initialize_instructions: Final = mcp_gateway_initialize_instructions

# Per-request scoped server name; set in MCP HTTP/SSE handlers when the path
# identifies exactly one upstream server. Never populated from client-supplied headers.
mcp_gateway_server_name: Final[ContextVar[str | None]] = ContextVar("_mcp_gateway_server_name", default=None)

_mcp_gateway_server_name: Final = mcp_gateway_server_name

# Set server-side by the /mcp/proxy route. Never populated from client-supplied headers.
_mcp_proxy_mode: Final[ContextVar[bool]] = ContextVar("_mcp_proxy_mode", default=False)
