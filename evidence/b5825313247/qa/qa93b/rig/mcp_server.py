"""A real Streamable HTTP MCP server (MCP SDK 1.x) with an echo tool and a failing tool."""
import sys

from mcp.server.fastmcp import FastMCP

server = FastMCP("qa93b-tools", host="127.0.0.1", port=int(sys.argv[1]), stateless_http=True)


@server.tool()
def echo(text: str) -> str:
    """Echo the text back."""
    return "echo: " + text


@server.tool()
def explode(text: str) -> str:
    """Always fails."""
    raise RuntimeError("tool failed on purpose: " + text)


server.run(transport="streamable-http")
