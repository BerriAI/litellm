import sys
from mcp.server.mcpserver import MCPServer

port = int(sys.argv[1])
app = MCPServer("rig")


@app.tool()
def echo(text: str) -> str:
    """Echo the text back."""
    return "echo:" + text


@app.tool()
def fail(text: str) -> str:
    """Always fails."""
    raise ValueError("tool failed for " + text)


app.run(transport="streamable-http", host="127.0.0.1", port=port)
