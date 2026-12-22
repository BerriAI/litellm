"""Call the gateway-native litellm_list_artifacts tool through the proxy's Streamable HTTP MCP endpoint."""
import asyncio
import json
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

url, key, traceparent, slm = sys.argv[1:5]


async def main() -> None:
    headers = {"Authorization": f"Bearer {key}", "traceparent": traceparent, "x-litellm-spend-logs-metadata": slm}
    async with streamablehttp_client(url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("litellm_list_artifacts", {"litellm_tool_target": "litellm_artifacts"})
            print(json.dumps({"isError": result.isError, "content": [c.text[:160] for c in result.content if hasattr(c, "text")]}))


asyncio.run(main())
