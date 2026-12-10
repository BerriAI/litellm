"""Serve the report's five upstream catalogs as real streamable-HTTP MCP servers on consecutive ports.

python litellm/scripts/mcp_usability/upstream.py --port 7101
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Final

import jsonschema
import uvicorn
from mcp import types
from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel.server import Server

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_usability.catalogs import SERVERS, ServerSpec, ToolSpec  # noqa: E402
from mcp_usability.tasks import RESPONDERS  # noqa: E402


def mcp_tool(spec: ToolSpec) -> types.Tool:
    return types.Tool(
        name=spec.name,
        title=spec.title,
        description=spec.description,
        inputSchema=spec.input_schema,
        outputSchema=spec.output_schema,
        annotations=types.ToolAnnotations(readOnlyHint=spec.read_only, destructiveHint=spec.destructive),
    )


def _result(payload: dict[str, object], *, is_error: bool, structured: bool) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(payload))],
        structuredContent=payload if structured and not is_error else None,
        isError=is_error,
    )


def call(server: ServerSpec, name: str, arguments: dict[str, object]) -> types.CallToolResult:
    spec: Final = next((tool for tool in server.tools if tool.name == name), None)
    if spec is None:
        return _result({"error": f"Unknown tool: {name}"}, is_error=True, structured=False)
    try:
        jsonschema.validate(arguments, spec.input_schema)
    except jsonschema.ValidationError as error:
        location: Final = "/".join(str(part) for part in error.absolute_path) or "<root>"
        detail: Final = f"{server.name}: invalid arguments for {name} at {location}: {error.message}"
        return _result({"error": detail}, is_error=True, structured=False)
    responder: Final = RESPONDERS.get((server.name, name))
    if responder is None:
        return _result({"tool": name, "results": []}, is_error=False, structured=spec.output_schema is not None)
    ok, payload = responder(arguments)
    return _result(payload, is_error=not ok, structured=spec.output_schema is not None)


def build_server(spec: ServerSpec) -> Server:
    tools: Final = [mcp_tool(tool) for tool in spec.tools]

    async def list_tools(
        _ctx: ServerRequestContext, _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def call_tool(_ctx: ServerRequestContext, params: types.CallToolRequestParams) -> types.CallToolResult:
        return call(spec, params.name, dict(params.arguments or {}))

    return Server(spec.name, instructions=spec.instructions, on_list_tools=list_tools, on_call_tool=call_tool)


async def serve(base_port: int) -> None:
    servers: Final = [
        uvicorn.Server(
            uvicorn.Config(
                build_server(spec).streamable_http_app(stateless_http=True, json_response=True),
                host="127.0.0.1",
                port=base_port + offset,
                log_level="warning",
            )
        )
        for offset, spec in enumerate(SERVERS)
    ]
    await asyncio.gather(*(server.serve() for server in servers))


if __name__ == "__main__":
    parser: Final = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7101)
    asyncio.run(serve(parser.parse_args().port))
