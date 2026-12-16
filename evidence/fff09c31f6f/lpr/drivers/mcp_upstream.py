"""Real MCP server (mcp SDK MCPServer, streamable HTTP, stateless, JSON responses) for the rig's MCP client leg."""
import sys

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

PORT = int(sys.argv[1])
service = MCPServer("lpr-echo")


@service.tool()
def add(a: int, b: int) -> int:
    return a + b


@service.tool()
def fail() -> str:
    raise ValueError("synthetic tool failure")


app = service.streamable_http_app(
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)
print(f"mcp upstream listening on 127.0.0.1:{PORT}", flush=True)
uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
