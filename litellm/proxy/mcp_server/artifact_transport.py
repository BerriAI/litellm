from collections.abc import Mapping, Sequence
from typing import Final

from fastapi import HTTPException
from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS, CallToolRequestParams, CallToolResult, ListToolsResult, PaginatedRequestParams
from starlette.requests import Request
from starlette.types import Receive, Scope, Send

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.ip_address_utils import IPAddressUtils
from litellm.proxy.mcp_server.artifact_tools import (
    ARTIFACT_SERVER_NAME,
    artifact_settings,
    artifact_tool_definitions,
    dispatch_artifact_tool,
)
from litellm.proxy.mcp_server.capabilities import GatewayVersionPolicy
from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var, mcp_active_toolset_id
from litellm.proxy.mcp_server.utils import LITELLM_MCP_SERVER_VERSION


async def serve_artifacts(
    scope: Scope,
    receive: Receive,
    send: Send,
    caller: UserAPIKeyAuth | None,
    servers: Sequence[str] | None,
    headers: Mapping[str, str] | None,
) -> None:
    if artifact_settings() is None:
        raise HTTPException(status_code=404, detail="Artifacts are disabled")
    tools: Final = await artifact_tool_definitions(caller, servers)
    if not tools or mcp_active_toolset_id.get() is not None:
        raise HTTPException(status_code=403, detail="Artifact tools are unavailable for this connection")

    async def list_tools(_ctx: ServerRequestContext, params: PaginatedRequestParams | None) -> ListToolsResult:
        if params is not None and params.cursor is not None:
            raise MCPError(code=INVALID_PARAMS, message="Invalid pagination cursor; start a fresh listing")
        return ListToolsResult(tools=list(tools))

    async def call_tool(ctx: ServerRequestContext, params: CallToolRequestParams) -> CallToolResult:
        token: Final = active_mcp_request_ctx_var.set(ctx)
        try:
            result: Final = await dispatch_artifact_tool(
                params.name,
                params.arguments,
                caller,
                scoped_to=servers,
                raw_headers=headers,
                client_ip=IPAddressUtils.get_mcp_client_ip(Request(scope)),
            )
        finally:
            active_mcp_request_ctx_var.reset(token)
        if result is None:
            raise MCPError(code=INVALID_PARAMS, message="Unknown Artifacts tool")
        return result

    server: Final = Server[object](
        ARTIFACT_SERVER_NAME, version=LITELLM_MCP_SERVER_VERSION, on_list_tools=list_tools, on_call_tool=call_tool
    )
    server.middleware.append(GatewayVersionPolicy())
    manager: Final = StreamableHTTPSessionManager(server, json_response=True, stateless=True)
    async with manager.run():
        await manager.handle_request(scope, receive, send)
