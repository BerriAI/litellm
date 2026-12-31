import time
from typing import Final

from fastapi import HTTPException
from pydantic import ConfigDict

from litellm.integrations.lens.proxy.adapter import Connection, delegated_identity
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.authorization_dependencies import get_log_team_lookup
from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
from litellm.proxy.mcp_server.outbound_credentials.httpx_auth import StaticHeaderAuth
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer

LENS_MCP_NAME: Final = "lens"
LENS_MCP_ID: Final = "5ff0a778-1048-57e6-94bc-2ae2e0f2979d"
_MCP_PATH: Final = "/lens/mcp"


class BuiltinLensServer(MCPServer):
    model_config = ConfigDict(frozen=True)


def configured_lens_server() -> BuiltinLensServer | None:
    connection: Final = Connection.from_env()
    if connection is None:
        return None
    return BuiltinLensServer(
        server_id=LENS_MCP_ID,
        server_name=LENS_MCP_NAME,
        name=LENS_MCP_NAME,
        url=connection.remote.endpoint(_MCP_PATH),
        transport=MCPTransport.http,
        protocol_version="auto",
        mcp_info={
            "server_name": LENS_MCP_NAME,
            "display_name": "LiteLLM Lens",
            "description": "Ask about agent runs, errors, and costs in your Lens traces.",
        },
    )


async def lens_upstream_auth(server: MCPServer, caller: UserAPIKeyAuth | None) -> StaticHeaderAuth:
    connection: Final = Connection.from_env()
    if connection is None or server.url != connection.remote.endpoint(_MCP_PATH):
        raise HTTPException(status_code=503, detail="Lens MCP connection is unavailable")
    if caller is None:
        raise MCPUpstreamAuthError(401, None, server.name, server_id=server.server_id)
    identity: Final = await delegated_identity(caller, await get_log_team_lookup())
    token: Final = connection.identity_token(identity, int(time.time()))
    if token is None:
        raise MCPUpstreamAuthError(401, None, server.name, server_id=server.server_id)
    return StaticHeaderAuth(f"Bearer {token}")
