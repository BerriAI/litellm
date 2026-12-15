from __future__ import annotations

import asyncio
import uuid
from typing import Final

import pytest
from e2e.mcp_native_read import Connection, ToolRequest, read_native
from integration._support.client import Gateway
from integration._support.mcp import ScriptedTool, register_mcp, scripted_peer, text_result, tool_calls
from mcp.types import TextContent
from pydantic import JsonValue

SCHEMA: Final = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
READ: Final = ToolRequest("read", {"id": "issue"})


@pytest.mark.asyncio
async def test_same_tool_on_two_servers(gateway: Gateway) -> None:
    with (
        scripted_peer(ScriptedTool("read", lambda _: text_result("first"), input_schema=SCHEMA)) as first,
        scripted_peer(ScriptedTool("read", lambda _: text_result("second"), input_schema=SCHEMA)) as second,
        gateway.scenario() as scenario,
    ):
        aliases: Final = ("first" + uuid.uuid4().hex[:8], "second" + uuid.uuid4().hex[:8])
        ids: Final[list[JsonValue]] = [
            register_mcp(scenario, peer, alias) for peer, alias in zip((first, second), aliases, strict=True)
        ]
        connections: Final = tuple(
            Connection(str(gateway.client.base_url), alias, scenario.key(object_permission={"mcp_servers": ids}))
            for alias in aliases
        )
        results: Final = await asyncio.gather(*(read_native(conn, READ) for conn in connections))
        assert [result.content for result in results] == [
            [TextContent(type="text", text="first")],
            [TextContent(type="text", text="second")],
        ]
        assert [len(tool_calls(peer.drain())) for peer in (first, second)] == [1, 1]
