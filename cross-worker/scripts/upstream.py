"""Two independent servers on one port: /pub/mcp and /int/mcp. Every list method pages
ITEMS items PAGE_SIZE at a time with an integer-offset cursor that any connection may
present, so the upstream never depends on an MCP session.
Usage: python upstream.py <port> <jsonl-log>
"""
import json
import sys
import time
from contextlib import AsyncExitStack, asynccontextmanager

import uvicorn
from mcp.server.lowlevel.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import (
    CallToolResult, ListPromptsResult, ListResourcesResult, ListResourceTemplatesResult,
    ListToolsResult, Prompt, Resource, ResourceTemplate, TextContent, Tool,
)
from starlette.applications import Starlette
from starlette.routing import Mount

ITEMS = 5
PAGE_SIZE = 2
PORT = int(sys.argv[1])
LOG = open(sys.argv[2], "a", buffering=1)


def window(params):
    start = int(params.cursor) if params is not None and params.cursor else 0
    end = min(start + PAGE_SIZE, ITEMS)
    return range(start, end), (str(end) if end < ITEMS else None)


def build(tag: str) -> Server:
    async def tools(context, params):
        idx, cursor = window(params)
        return ListToolsResult(
            tools=[Tool(name=f"{tag}_tool{i}", input_schema={"type": "object", "properties": {}}) for i in idx],
            next_cursor=cursor,
            meta={"revision": "stable"},
        )

    async def prompts(context, params):
        idx, cursor = window(params)
        return ListPromptsResult(prompts=[Prompt(name=f"{tag}_prompt{i}") for i in idx], next_cursor=cursor)

    async def resources(context, params):
        idx, cursor = window(params)
        return ListResourcesResult(
            resources=[Resource(name=f"{tag}_resource{i}", uri=f"{tag}://item{i}") for i in idx], next_cursor=cursor
        )

    async def templates(context, params):
        idx, cursor = window(params)
        return ListResourceTemplatesResult(
            resource_templates=[
                ResourceTemplate(name=f"{tag}_template{i}", uri_template=f"{tag}{i}://{{item}}") for i in idx
            ],
            next_cursor=cursor,
        )

    async def call(context, params):
        return CallToolResult(content=[TextContent(type="text", text="ok")])

    return Server(
        f"synthetic-{tag}",
        on_list_tools=tools, on_list_prompts=prompts, on_list_resources=resources,
        on_list_resource_templates=templates, on_call_tool=call,
    )


managers = {
    tag: StreamableHTTPSessionManager(
        build(tag), stateless=True, json_response=True,
        security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    for tag in ("pub", "int")
}


def logged(tag, handler):
    async def app(scope, receive, send):
        if scope["type"] != "http":
            return await handler(scope, receive, send)
        chunks = []

        async def tee():
            message = await receive()
            if message["type"] == "http.request":
                chunks.append(message.get("body", b""))
            return message

        status = {}

        async def tap(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        await handler(scope, tee, tap)
        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        try:
            body = json.loads(b"".join(chunks) or b"{}")
        except ValueError:
            body = {}
        LOG.write(json.dumps({
            "ts": round(time.time(), 3), "server": tag, "http": scope["method"],
            "rpc": body.get("method") if isinstance(body, dict) else None,
            "cursor": (body.get("params") or {}).get("cursor") if isinstance(body, dict) else None,
            "has_mcp_session_id": "mcp-session-id" in headers, "status": status.get("code"),
        }) + "\n")

    return app


@asynccontextmanager
async def lifespan(app):
    async with AsyncExitStack() as stack:
        for manager in managers.values():
            await stack.enter_async_context(manager.run())
        yield


app = Starlette(
    routes=[Mount(f"/{tag}/mcp", app=logged(tag, manager.handle_request)) for tag, manager in managers.items()],
    lifespan=lifespan,
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
