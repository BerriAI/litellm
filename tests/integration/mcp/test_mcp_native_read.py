from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import AsyncExitStack
from itertools import chain
from typing import Final

import pytest
from e2e.mcp_native_read import (
    Connection,
    DiscoveryError,
    ToolRequest,
    discover,
    open_session,
    read_native,
    reference_pages,
)
from integration._support.client import Gateway
from integration._support.mcp import (
    ScriptedTool,
    paginated_mcp_peer,
    register_mcp,
    scripted_peer,
    text_result,
    tool_calls,
)
from mcp.types import CallToolRequest, ListToolsRequest, TextContent
from pydantic import BaseModel, JsonValue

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


class _PeerRequest(BaseModel, frozen=True):
    headers: dict[bytes, bytes]
    body: dict[str, JsonValue]


def _assert_three_pages(events: tuple[dict[str, object], ...], session_bound: bool) -> None:
    posts: Final = (_PeerRequest.model_validate(event) for event in events if "body" in event)
    listing: Final = tuple(post for post in posts if post.body.get("method") == "tools/list")
    sessions: Final = {post.headers.get(b"mcp-session-id") for post in listing}
    assert len(sessions) == 1
    assert (None not in sessions) == session_bound
    params: Final = (ListToolsRequest.model_validate(post.body).params for post in listing)
    first, second, third = (item.cursor if item else None for item in params)
    assert first is None and second and third and second != third


_BOUND_SERVERS: Final = os.getenv("LITELLM_MCP_SESSION_BOUND_LISTING_SERVERS", "").split(",")
_CURSOR_MODES: Final = ("portable", "session-bound") if "bound" in map(str.strip, _BOUND_SERVERS) else ("portable",)


@pytest.mark.parametrize("aggregate", [True, False], ids=["aggregate", "single-server"])
@pytest.mark.parametrize("cursor_mode", _CURSOR_MODES)
@pytest.mark.asyncio
async def test_member_discovers_every_page_before_calling_the_second_tool(
    gateway: Gateway, aggregate: bool, cursor_mode: str
) -> None:
    session_bound: Final = cursor_mode == "session-bound"
    with (
        paginated_mcp_peer(page_size=1, total_tools=3, session_bound=session_bound) as peer,
        paginated_mcp_peer(page_size=2, total_tools=2) as healthy,
        gateway.scenario() as scenario,
    ):
        alias: Final = "bound" if session_bound else "pages" + uuid.uuid4().hex[:8]
        other: Final = "other" + uuid.uuid4().hex[:8]
        servers: Final[list[JsonValue]] = [register_mcp(scenario, peer, alias), register_mcp(scenario, healthy, other)]
        team: Final = scenario.team(object_permission={"mcp_servers": servers})
        member: Final = scenario.key(team_id=team, user_id=scenario.member(team))
        path: Final = "/mcp/" if aggregate else f"/{alias}/mcp"
        url: Final = str(gateway.client.base_url).rstrip("/") + path
        scope: Final = {"x-mcp-servers": f"{alias},{other}"} if aggregate else {}
        headers: Final = {"Authorization": f"Bearer {member}", **scope}
        names: Final = (f"{alias}-add0", f"{alias}-add1", f"{alias}-add2")
        expected: Final = names + ((f"{other}-add0", f"{other}-add1") if aggregate else ())
        request: Final = ToolRequest("add1", {"a": 3, "b": 4}, later_page_catalog=frozenset(expected))
        peer.drain()
        async with asyncio.timeout(60), AsyncExitStack() as stack:
            session: Final = await open_session(stack, url, headers, require_complete=True)
            try:
                name: Final = await discover(session, names[1], request)
            finally:
                listing: Final = peer.drain()
                assert not tool_calls(listing)
            _assert_three_pages(listing, session_bound)
            result: Final = await session.call_tool(name, dict(request.arguments))
        assert not result.is_error and result.content == [TextContent(type="text", text="7")]
        (call,) = tool_calls(peer.drain())
        params: Final = CallToolRequest.model_validate(call["body"]).params
        assert (params.name, params.arguments) == ("add1", {"a": 3, "b": 4})
        assert not tool_calls(healthy.drain())
