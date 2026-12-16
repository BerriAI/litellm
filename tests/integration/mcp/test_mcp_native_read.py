from __future__ import annotations

import asyncio
import uuid
from itertools import chain
from typing import Final

import pytest
from e2e.mcp_native_read import Connection, DiscoveryError, ToolRequest, read_native, reference_pages
from integration._support.client import Gateway
from integration._support.mcp import (
    ScriptedTool,
    paginated_mcp_peer,
    register_mcp,
    scripted_peer,
    text_result,
    tool_calls,
)
from mcp.types import CallToolRequest, TextContent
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


@pytest.mark.parametrize("hide_last_tool", [False, True], ids=["complete", "missing-final-tool"])
@pytest.mark.asyncio
async def test_member_calls_a_later_tool_only_after_complete_discovery(gateway: Gateway, hide_last_tool: bool) -> None:
    with paginated_mcp_peer(page_size=1, total_tools=3) as peer, gateway.scenario() as scenario:
        pages: Final = await reference_pages(peer.url, "reference-stub")
        assert pages == (("add0",), ("add1",), ("add2",))
        alias: Final = "pages" + uuid.uuid4().hex[:8]
        names: Final = tuple(chain.from_iterable(pages))
        server: Final = register_mcp(scenario, peer, alias, allowed_tools=list(names[:-1] if hide_last_tool else names))
        team: Final = scenario.team(object_permission={"mcp_servers": [server]})
        member: Final = scenario.key(team_id=team, user_id=scenario.member(team))
        connection: Final = Connection(str(gateway.client.base_url), alias, member)
        catalog: Final = frozenset(f"{alias}-{name}" for name in names)
        request: Final = ToolRequest("add1", {"a": 3, "b": 4}, strict_result=True, later_page_catalog=catalog)
        if hide_last_tool:
            with pytest.raises(DiscoveryError, match="catalog"):
                await read_native(connection, request)
            assert not tool_calls(peer.drain())
            return
        result: Final = await read_native(connection, request)
        assert result.content == [TextContent(type="text", text="7")]
        (call,) = tool_calls(peer.drain())
        params: Final = CallToolRequest.model_validate(call["body"]).params
        assert (params.name, params.arguments) == ("add1", {"a": 3, "b": 4})
