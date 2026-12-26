from __future__ import annotations

import asyncio
from dataclasses import replace
from threading import Event
from typing import Final

import pytest
from e2e.mcp_native_read import (
    CleanupError,
    Connection,
    DiscoveryError,
    InvocationError,
    ToolRequest,
    read_native,
    reference_pages,
)
from integration._support.client import eventually
from integration._support.mcp import JsonRpc, jsonrpc_error, jsonrpc_reply, paginated_mcp_peer, text_result
from integration._support.wire import Reply, Request, wire_server
from mcp.shared.exceptions import MCPError
from mcp.types import TextContent
from pydantic import BaseModel, ConfigDict, Field, JsonValue

SCHEMA: Final = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
READ: Final = ToolRequest("read", {"id": "issue"})


class Rpc(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: int | str | None = None
    method: str
    params: dict[str, JsonValue] = Field(default_factory=dict)


def initialize(body: Rpc) -> Reply:
    init: Final = jsonrpc_reply(
        body.id,
        {
            "protocolVersion": body.params["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "owned", "version": "1"},
        },
    )
    return replace(init, headers={"Mcp-Session-Id": "owned"})


@pytest.mark.parametrize(
    "interrupt,delete_status", [("timeout", 204), ("cancel", 204), ("cancel", 500), ("invocation", 500)]
)
@pytest.mark.asyncio
async def test_interrupt_closes_session(interrupt: str, delete_status: int) -> None:
    listing: Final = asyncio.Event()
    loop: Final = asyncio.get_running_loop()
    release: Final = Event()

    def respond(request: Request) -> Reply:
        if request.method == "DELETE":
            return Reply(status=204 if release.is_set() else delete_status)
        if request.method != "POST":
            return Reply(status=405)
        body: Final = Rpc.model_validate_json(request.body)
        if body.id is None:
            return Reply(status=202)
        if body.method == "initialize":
            return initialize(body)
        if body.method == "tools/list" and (release.is_set() or interrupt == "invocation"):
            return jsonrpc_reply(body.id, {"tools": [{"name": "a-read", "inputSchema": SCHEMA}]})
        if release.is_set():
            return jsonrpc_reply(body.id, text_result("recovered"))
        loop.call_soon_threadsafe(listing.set)
        return Reply(chunks=(b"{}",), gate_before_first=release)

    with wire_server(respond, keep_alive=True) as wire:
        connection: Final = Connection(wire.url, "a", "test-key")
        before: Final = asyncio.all_tasks()
        task: Final = asyncio.create_task(read_native(connection, READ, timeout=3))
        try:
            await asyncio.wait_for(listing.wait(), timeout=5)
            with pytest.raises(RuntimeError, match="read in progress"):
                await read_native(connection, READ)
            if interrupt == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError) as cancelled:
                    await task
                assert task.cancelled()
                if delete_status == 500:
                    assert cancelled.value.__notes__ == ["session cleanup failed"]
            elif interrupt == "invocation":
                with pytest.raises(InvocationError) as failed:
                    await task
                assert isinstance(failed.value.__cause__, TimeoutError)
                assert failed.value.__notes__ == ["session cleanup failed"]
            else:
                with pytest.raises(TimeoutError):
                    await task
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert asyncio.all_tasks() == before
        requests: Final = wire.drain()
        assert [item.headers["mcp-session-id"] for item in requests if item.method == "DELETE"] == ["owned"]
        assert sum(item.method == "GET" for item in requests) <= 1
        methods: Final = [Rpc.model_validate_json(item.body).method for item in requests if item.method == "POST"]
        assert methods.count("tools/list") == 1
        assert methods.count("tools/call") == int(interrupt == "invocation")
        assert eventually(wire.open_connections, lambda count: count == 0, seconds=2) == 0
        result: Final = await read_native(connection, READ)
        assert result.content == [TextContent(type="text", text="recovered")]
        assert eventually(wire.open_connections, lambda count: count == 0, seconds=2) == 0


@pytest.mark.parametrize(
    "duplicate,delete_status,strict_result",
    [(False, 204, False), (True, 204, False), (False, 500, False), (False, 204, True)],
)
@pytest.mark.asyncio
async def test_discovery_finishes_before_execution(duplicate: bool, delete_status: int, strict_result: bool) -> None:
    def respond(request: Request) -> Reply:
        if request.method == "DELETE":
            return Reply(status=delete_status)
        if request.method != "POST":
            return Reply(status=405)
        body: Final = Rpc.model_validate_json(request.body)
        if body.id is None:
            return Reply(status=202)
        identity: Final = body.id
        if body.method == "initialize":
            return initialize(body)
        if body.method == "tools/list":
            first: Final = "cursor" not in body.params
            name: Final = "a-read" if duplicate or not first else "a-read-more"
            return jsonrpc_reply(
                identity,
                {
                    "tools": [{"name": name, "inputSchema": SCHEMA}],
                    **({"nextCursor": "opaque / +"} if first else {}),
                },
            )
        return jsonrpc_reply(identity, {**text_result("marker"), "providerTrace": "test"})

    with wire_server(respond, keep_alive=True) as wire:
        before: Final = asyncio.all_tasks()
        connection: Final = Connection(wire.url + "/prefix", "a", "test-key")
        if duplicate:
            with pytest.raises(DiscoveryError, match="ambiguous tool"):
                await read_native(connection, READ)
        elif strict_result:
            with pytest.raises(InvocationError, match="call failed"):
                await read_native(connection, replace(READ, strict_result=True))
        elif delete_status == 500:
            with pytest.raises(CleanupError, match="session termination failed"):
                await read_native(connection, READ)
        else:
            result: Final = await read_native(connection, READ)
            assert result.content == [TextContent(type="text", text="marker")]
        requests: Final = wire.drain()
        assert [item.target for item in requests if item.method == "DELETE"] == ["/prefix/mcp"]
        posts: Final = tuple(item for item in requests if item.method == "POST")
        assert {item.target for item in posts} == {"/prefix/mcp"}
        assert {item.headers["x-mcp-servers"] for item in posts} == {"a"}
        assert {item.headers["authorization"] for item in posts} == {"Bearer " + connection.key}
        assert {item.headers.get("x-litellm-enable-message-redaction") for item in posts} == {"true"}
        bodies: Final = tuple(Rpc.model_validate_json(item.body) for item in posts)
        assert [body.params["cursor"] for body in bodies if "cursor" in body.params] == ["opaque / +"]
        calls: Final = [body.params for body in bodies if body.method == "tools/call"]
        assert calls == ([] if duplicate else [{"name": "a-read", "arguments": {"id": "issue"}}])
        assert eventually(wire.open_connections, lambda count: count == 0, seconds=2) == 0
        assert asyncio.all_tasks() == before


@pytest.mark.asyncio
async def test_reference_walks_session_bound_cursors_without_calling_a_tool() -> None:
    with paginated_mcp_peer(page_size=1, total_tools=3, session_bound=True) as peer:
        assert await reference_pages(peer.url, "reference-stub") == (("add0",), ("add1",), ("add2",))
        methods: Final = tuple(Rpc.model_validate(event["body"]).method for event in peer.drain() if "body" in event)
        assert tuple(method for method in methods if method.startswith("tools/")) == ("tools/list",) * 3


@pytest.mark.parametrize(
    "status,delete_status,reason",
    [(200, 204, None), (403, 204, "access denied"), (503, 204, "unavailable"), (200, 500, "cleanup failed")],
)
@pytest.mark.asyncio
async def test_reference_requires_successful_continuation_and_cleanup(
    status: int, delete_status: int, reason: str | None
) -> None:
    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(status=delete_status if request.method == "DELETE" else 405)
        body: Final = Rpc.model_validate_json(request.body)
        if body.id is None:
            return Reply(status=202)
        if body.method == "initialize":
            return initialize(body)
        if "cursor" not in body.params:
            return jsonrpc_reply(body.id, {"tools": [{"name": "guide", "inputSchema": SCHEMA}], "nextCursor": "next"})
        if status != 200:
            return Reply(status=status)
        return jsonrpc_reply(body.id, {"tools": [{"name": "read", "inputSchema": SCHEMA}]})

    with wire_server(respond, keep_alive=True) as wire:
        if reason is None:
            assert await reference_pages(wire.url, "reference-stub") == (("guide",), ("read",))
        else:
            with pytest.raises(DiscoveryError, match=reason):
                await reference_pages(wire.url, "reference-stub")
        traffic: Final = wire.drain()
        posts: Final = tuple(Rpc.model_validate_json(item.body) for item in traffic if item.method == "POST")
        assert [body.method for body in posts if body.method.startswith("tools/")] == ["tools/list", "tools/list"]
        assert [item.headers["mcp-session-id"] for item in traffic if item.method == "DELETE"] == ["owned"]


@pytest.mark.parametrize(
    "pages,reason",
    [
        pytest.param((("guide",), ("read",), ("other",)), None, id="complete"),
        pytest.param((("guide",), ("read", "other")), "incomplete tool result", id="unfinished-call"),
        pytest.param((("other", "guide"), ("read",)), None, id="reordered"),
        pytest.param(((), ("guide", "read", "other")), "first page", id="empty-first-page"),
        pytest.param((("guide", "read", "other"),), "first page", id="unpaginated"),
        pytest.param((("guide", "read"), ("other",)), "first page", id="early-target"),
        pytest.param((("guide",), ("read",)), "catalog", id="truncated-after-target"),
        pytest.param((("guide",), ("read", "wrong")), "catalog", id="wrong-tool"),
        pytest.param((("guide",), ("read", "guide", "other")), "catalog", id="duplicate-across-pages"),
        pytest.param((("guide",), ("read", "other", "extra")), "catalog", id="extra-tool"),
    ],
)
@pytest.mark.asyncio
async def test_later_page_read_requires_the_complete_catalog(
    pages: tuple[tuple[str, ...], ...], reason: str | None
) -> None:
    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(status=204 if request.method == "DELETE" else 405)
        body: Final = Rpc.model_validate_json(request.body)
        if body.id is None:
            return Reply(status=202)
        if body.method == "initialize":
            return initialize(body)
        if body.method == "tools/list":
            index: Final = int(str(body.params.get("cursor", "0")))
            tools: Final = [{"name": f"a-{name}", "inputSchema": SCHEMA} for name in pages[index]]
            following: Final = {"nextCursor": str(index + 1)} if index + 1 < len(pages) else {}
            meta: Final = {"litellm.ai/server_outcomes": {"a": {"status": "ok", "tool_count": len(tools)}}}
            return jsonrpc_reply(body.id, {"tools": tools, "_meta": meta, **following})
        result: Final = text_result("private marker")
        if reason == "incomplete tool result":
            return jsonrpc_reply(body.id, {**result, "resultType": "input_required"})
        return jsonrpc_reply(body.id, result)

    with wire_server(respond, keep_alive=True) as wire:
        connection: Final = Connection(wire.url, "a", "test-key")
        request: Final = replace(
            READ, strict_result=True, later_page_catalog=frozenset(("a-guide", "a-read", "a-other"))
        )
        if reason == "incomplete tool result":
            with pytest.raises(InvocationError, match=reason):
                await read_native(connection, request)
        elif reason is not None:
            with pytest.raises(DiscoveryError, match=reason):
                await read_native(connection, request)
        else:
            result: Final = await read_native(connection, request)
            assert result.content == [TextContent(type="text", text="private marker")]
        traffic: Final = wire.drain()
        posts: Final = tuple(item for item in traffic if item.method == "POST")
        assert {item.headers.get("mcp-session-id") for item in posts[1:]} == {"owned"}
        bodies: Final = tuple(Rpc.model_validate_json(item.body) for item in posts)
        calls: Final = [body.params for body in bodies if body.method == "tools/call"]
        should_call: Final = reason in (None, "incomplete tool result")
        assert calls == ([{"name": "a-read", "arguments": {"id": "issue"}}] if should_call else [])
        if should_call:
            assert [body.method for body in bodies if body.method.startswith("tools/")] == [
                *(["tools/list"] * len(pages)),
                "tools/call",
            ]
        assert sum(item.method == "DELETE" for item in traffic) == 1


@pytest.mark.parametrize(
    "failure", ["stale-cursor", "repeat-cursor", "partial", "input-required", "missing-count", "wrong-count"]
)
@pytest.mark.asyncio
async def test_failed_continuation_after_matching_all_tools_prevents_the_read(failure: str) -> None:
    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(status=204 if request.method == "DELETE" else 405)
        body: Final = Rpc.model_validate_json(request.body)
        if body.id is None:
            return Reply(status=202)
        if body.method == "initialize":
            return initialize(body)
        if body.method != "tools/list":
            return jsonrpc_reply(body.id, text_result("unexpected execution"))
        if "cursor" not in body.params:
            return jsonrpc_reply(body.id, {"tools": [{"name": "a-guide", "inputSchema": SCHEMA}], "nextCursor": "next"})
        if body.params["cursor"] == "next":
            return jsonrpc_reply(body.id, {"tools": [{"name": "a-read", "inputSchema": SCHEMA}], "nextCursor": "last"})
        if failure == "stale-cursor":
            return jsonrpc_error(body.id, -32602, "Stale pagination cursor for this session")
        if failure == "repeat-cursor":
            return jsonrpc_reply(body.id, {"tools": [], "nextCursor": "next"})
        if failure == "input-required":
            return jsonrpc_reply(body.id, {"tools": [], "resultType": "input_required"})
        outcome: Final[JsonRpc] = {
            "partial": {"status": "internal"},
            "missing-count": {"status": "ok"},
            "wrong-count": {"status": "ok", "tool_count": 1},
        }[failure]
        meta: Final = {"litellm.ai/server_outcomes": {"a": outcome}}
        return jsonrpc_reply(body.id, {"tools": [], "_meta": meta})

    with wire_server(respond, keep_alive=True) as wire:
        request: Final = replace(READ, later_page_catalog=frozenset(("a-guide", "a-read")))
        if failure == "stale-cursor":
            with pytest.raises(MCPError) as error:
                await read_native(Connection(wire.url, "a", "test-key"), request)
            assert error.value.code == -32602
        else:
            reason: Final = "invalid cursor" if failure == "repeat-cursor" else "incomplete listing"
            with pytest.raises(DiscoveryError, match=reason):
                await read_native(Connection(wire.url, "a", "test-key"), request)
        traffic: Final = wire.drain()
        bodies: Final = tuple(Rpc.model_validate_json(item.body) for item in traffic if item.method == "POST")
        assert [body.params.get("cursor") for body in bodies if body.method == "tools/list"] == [None, "next", "last"]
        assert all(body.method != "tools/call" for body in bodies)
        assert sum(item.method == "DELETE" for item in traffic) == 1


@pytest.mark.parametrize(
    "case,reason",
    [
        ("missing", "missing tool"),
        ("empty", "invalid cursor"),
        ("repeat", "invalid cursor"),
        ("limit", "incomplete listing"),
        ("required", "changed required arguments"),
        ("type", "changed argument type"),
    ],
)
@pytest.mark.asyncio
async def test_discovery_rejection_never_sends_call(case: str, reason: str) -> None:
    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(status=204 if request.method == "DELETE" else 405)
        body: Final = Rpc.model_validate_json(request.body)
        if body.id is None:
            return Reply(status=202)
        if body.method == "initialize":
            return initialize(body)
        if body.method == "tools/list":
            name: Final = "a-read-more" if case == "missing" else "a-read"
            schema = SCHEMA
            if case == "required":
                schema = {**SCHEMA, "required": ["id", "other"]}
            elif case == "type":
                schema = {**SCHEMA, "properties": {"id": {"type": "integer"}}}
            page: Final = int(str(body.params.get("cursor", "0")))
            cursor: Final = {"empty": "", "repeat": "1", "limit": str(page + 1)}.get(case)
            tools: Final = [{"name": name, "inputSchema": schema}] if page == 0 else []
            return jsonrpc_reply(body.id, {"tools": tools, **({"nextCursor": cursor} if cursor is not None else {})})
        return jsonrpc_reply(body.id, text_result("unexpected execution"))

    with wire_server(respond, keep_alive=True) as wire:
        before: Final = asyncio.all_tasks()
        with pytest.raises(DiscoveryError, match=reason):
            await read_native(Connection(wire.url, "a", "test-key"), READ)
        requests: Final = wire.drain()
        posts: Final = tuple(Rpc.model_validate_json(item.body).method for item in requests if item.method == "POST")
        assert "tools/call" not in posts
        assert posts.count("tools/list") == {"repeat": 2, "limit": 32}.get(case, 1)
        assert sum(item.method == "DELETE" for item in requests) == 1
        assert eventually(wire.open_connections, lambda count: count == 0, seconds=2) == 0
        assert asyncio.all_tasks() == before


@pytest.mark.asyncio
async def test_initialization_rejection_releases_connection() -> None:
    def respond(request: Request) -> Reply:
        return Reply(status=403 if request.method == "POST" else 405)

    with wire_server(respond, keep_alive=True) as wire:
        before: Final = asyncio.all_tasks()
        connection: Final = Connection(wire.url, "a", "test-key")
        for _ in range(2):
            with pytest.raises(MCPError, match="Server returned an error response"):
                await read_native(connection, READ)
            assert eventually(wire.open_connections, lambda count: count == 0, seconds=2) == 0
        requests: Final = wire.drain()
        assert [item.method for item in requests] == ["POST", "POST"]
        assert [Rpc.model_validate_json(item.body).method for item in requests] == ["initialize", "initialize"]
        assert asyncio.all_tasks() == before


@pytest.mark.parametrize("catalog", [None, frozenset(("a-guide", "a-read"))], ids=["ordinary", "later-page"])
@pytest.mark.asyncio
async def test_two_pages_share_one_read_deadline(catalog: frozenset[str] | None) -> None:
    loop: Final = asyncio.get_running_loop()
    first_release: Final = Event()
    second_release: Final = Event()

    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(status=204 if request.method == "DELETE" else 405)
        body: Final = Rpc.model_validate_json(request.body)
        if body.id is None:
            return Reply(status=202)
        if body.method == "initialize":
            return initialize(body)
        if body.method == "tools/list":
            first: Final = "cursor" not in body.params
            release: Final = first_release if first else second_release
            loop.call_soon_threadsafe(loop.call_later, 2, release.set)
            page: Final[JsonRpc] = (
                {"tools": [{"name": "a-guide", "inputSchema": SCHEMA}], "nextCursor": "next"}
                if first
                else {"tools": [{"name": "a-read", "inputSchema": SCHEMA}]}
            )
            reply: Final = jsonrpc_reply(body.id, page)
            return replace(reply, chunks=(reply.body,), gate_before_first=release)
        return jsonrpc_reply(body.id, text_result("unexpected execution"))

    with wire_server(respond, keep_alive=True) as wire:
        before: Final = asyncio.all_tasks()
        try:
            with pytest.raises(TimeoutError):
                await read_native(
                    Connection(wire.url, "a", "test-key"), replace(READ, later_page_catalog=catalog), timeout=3
                )
            assert not second_release.is_set()
        finally:
            first_release.set()
            second_release.set()
        requests: Final = wire.drain()
        posts: Final = tuple(Rpc.model_validate_json(item.body).method for item in requests if item.method == "POST")
        assert posts.count("tools/list") == 2
        assert "tools/call" not in posts
        assert sum(item.method == "DELETE" for item in requests) == 1
        assert eventually(wire.open_connections, lambda count: count == 0, seconds=2) == 0
        assert asyncio.all_tasks() == before


@pytest.mark.asyncio
async def test_stalled_delete_reports_cleanup_timeout() -> None:
    release: Final = Event()

    def respond(request: Request) -> Reply:
        if request.method == "DELETE":
            return Reply(chunks=(b"{}",), gate_before_first=release)
        if request.method != "POST":
            return Reply(status=405)
        body: Final = Rpc.model_validate_json(request.body)
        if body.id is None:
            return Reply(status=202)
        if body.method == "initialize":
            return initialize(body)
        if body.method == "tools/list":
            return jsonrpc_reply(body.id, {"tools": [{"name": "a-read", "inputSchema": SCHEMA}]})
        return jsonrpc_reply(body.id, text_result("marker"))

    with wire_server(respond, keep_alive=True) as wire:
        before: Final = asyncio.all_tasks()
        try:
            with pytest.raises(CleanupError) as failure:
                await read_native(Connection(wire.url, "a", "test-key"), READ)
        finally:
            release.set()
        assert isinstance(failure.value.__cause__, TimeoutError)
        assert eventually(wire.open_connections, lambda count: count == 0, seconds=2) == 0
        assert asyncio.all_tasks() == before
        assert [item.target for item in wire.drain() if item.method == "DELETE"] == ["/mcp"]
