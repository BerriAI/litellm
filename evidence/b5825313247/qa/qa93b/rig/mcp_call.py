"""An MCP client calling one tool through the proxy's Streamable HTTP MCP endpoint."""
import asyncio
import json
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

url, key, traceparent, slm, tool, text = sys.argv[1:7]


async def main() -> None:
    headers = {"Authorization": f"Bearer {key}", "traceparent": traceparent, "x-litellm-spend-logs-metadata": slm}
    try:
        async with streamablehttp_client(url, headers=headers) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool, {} if tool.startswith("litellm_") else {"text": text})
                print(json.dumps({"isError": result.isError, "content": [c.text for c in result.content if hasattr(c, "text")]}))
    except Exception as e:  # what the MCP client user sees
        print(json.dumps({"client_error": type(e).__name__, "detail": str(e)[:300]}))


asyncio.run(main())
