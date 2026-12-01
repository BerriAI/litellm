from dataclasses import dataclass
from typing import Final

import pytest
from mcp.types import CallToolResult, TextContent

import litellm
from litellm.caching.caching import Cache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.mcp_server.tool_response_cache import cached_tool_response
from litellm.types.mcp_server.mcp_server_manager import MCPServer


@dataclass
class _Clock:
    now: float = 1000

    def __call__(self) -> float:
        return self.now


@dataclass
class _Upstream:
    calls: int = 0
    failed: bool = False

    async def call(self) -> CallToolResult:
        self.calls += 1
        return CallToolResult(content=[TextContent(type="text", text=str(self.calls))], is_error=self.failed)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    from litellm.proxy import proxy_server

    clock: Final = _Clock()
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    monkeypatch.setattr(litellm, "cache", Cache(_backend=InMemoryCache(clock=clock)))
    return clock


def _server(*, byok: bool = False) -> MCPServer:
    return MCPServer(
        server_id="search",
        name="search",
        transport="http",
        is_byok=byok,
        mcp_info={"tool_response_cache": {"ttl": 5, "tools": ["search"]}},
    )


@pytest.mark.asyncio
async def test_shared_results_use_canonical_arguments_and_expire(clock: _Clock) -> None:
    upstream: Final = _Upstream()
    server: Final = _server()
    first: Final = UserAPIKeyAuth(user_id="alice")
    second: Final = UserAPIKeyAuth(user_id="bob")
    result: Final = await cached_tool_response(
        upstream.call,
        server=server,
        tool="search",
        arguments={"query": "one", "limit": 5},
        auth=first,
        credential="shared",
        caller_specific=False,
        logging=None,
    )
    repeated: Final = await cached_tool_response(
        upstream.call,
        server=server,
        tool="search",
        arguments={"limit": 5, "query": "one"},
        auth=second,
        credential="shared",
        caller_specific=False,
        logging=None,
    )
    different: Final = await cached_tool_response(
        upstream.call,
        server=server,
        tool="search",
        arguments={"query": "two", "limit": 5},
        auth=second,
        credential="shared",
        caller_specific=False,
        logging=None,
    )
    clock.now += 6
    expired: Final = await cached_tool_response(
        upstream.call,
        server=server,
        tool="search",
        arguments={"query": "one", "limit": 5},
        auth=first,
        credential="shared",
        caller_specific=False,
        logging=None,
    )
    assert (repeated, different.content[0], expired.content[0], upstream.calls) == (
        result,
        TextContent(type="text", text="2"),
        TextContent(type="text", text="3"),
        3,
    )


@pytest.mark.asyncio
async def test_error_results_and_unlisted_tools_are_never_cached(clock: _Clock) -> None:
    upstream: Final = _Upstream(failed=True)
    server: Final = _server()
    failed: Final = await cached_tool_response(
        upstream.call,
        server=server,
        tool="search",
        arguments={},
        auth=None,
        credential=None,
        caller_specific=False,
        logging=None,
    )
    upstream.failed = False
    recovered: Final = await cached_tool_response(
        upstream.call,
        server=server,
        tool="search",
        arguments={},
        auth=None,
        credential=None,
        caller_specific=False,
        logging=None,
    )
    for _ in range(2):
        await cached_tool_response(
            upstream.call,
            server=server,
            tool="write",
            arguments={},
            auth=None,
            credential=None,
            caller_specific=False,
            logging=None,
        )
    assert (failed.is_error, recovered.is_error, upstream.calls) == (True, False, 4)


@pytest.mark.asyncio
async def test_byok_results_are_isolated_by_user_and_credential(clock: _Clock) -> None:
    upstream: Final = _Upstream()
    server: Final = _server(byok=True)
    first: Final = UserAPIKeyAuth(user_id="alice")
    second: Final = UserAPIKeyAuth(user_id="bob")
    for auth, credential in ((first, "same"), (second, "same"), (first, "rotated"), (first, "rotated")):
        await cached_tool_response(
            upstream.call,
            server=server,
            tool="search",
            arguments={},
            auth=auth,
            credential=credential,
            caller_specific=False,
            logging=None,
        )
    assert upstream.calls == 3
