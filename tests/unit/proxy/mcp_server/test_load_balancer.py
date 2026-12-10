import asyncio
import queue
from collections.abc import Mapping
from typing import Final

import httpx2
import pytest
from mcp import MCPError
from mcp.types import CONNECTION_CLOSED, CallToolResult
from pydantic import TypeAdapter

from litellm.proxy.mcp_server.load_balancer import (
    MCPLoadBalancer,
    MCPLoadBalancingConfig,
    MCPUpstream,
    ReplicaAttempt,
)
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp import MCPTransport
from tests._support.mcp_count_tool_upstream import count_tool_upstream

_STABLE: Final = "http://stable.example.test/mcp"
_CANARY: Final = "http://canary.example.test/mcp"


async def _selected(attempt: ReplicaAttempt) -> str:
    return attempt.url


@pytest.mark.asyncio
@pytest.mark.parametrize("weighted", (False, True))
async def test_replica_distribution_matches_the_configured_weights(weighted: bool) -> None:
    pool: Final = MCPLoadBalancer(
        "tools",
        MCPLoadBalancingConfig(
            upstreams=(MCPUpstream(url=_STABLE, weight=3), MCPUpstream(url=_CANARY)),
            strategy="weighted" if weighted else "round_robin",
        ),
    )
    selected: Final = tuple([await pool.run(_selected) for _ in range(8)])
    assert selected == ((_STABLE, _CANARY, _STABLE, _STABLE) * 2 if weighted else (_STABLE, _CANARY) * 4)


@pytest.mark.asyncio
async def test_least_connections_uses_an_idle_replica_and_frees_cancelled_attempts() -> None:
    pool: Final = MCPLoadBalancer(
        "tools",
        MCPLoadBalancingConfig(
            upstreams=(MCPUpstream(url=_STABLE), MCPUpstream(url=_CANARY)),
            strategy="least_connections",
        ),
    )
    started: Final[asyncio.Future[str]] = asyncio.get_running_loop().create_future()
    wait: Final = asyncio.Event()

    async def hold(attempt: ReplicaAttempt) -> None:
        started.set_result(attempt.url)
        await wait.wait()

    pending: Final = asyncio.create_task(pool.run(hold))
    assert await started == _STABLE
    assert (await pool.run(_selected), await pool.run(_selected)) == (_CANARY, _CANARY)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert await pool.run(_selected) == _STABLE


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outage",
    (
        ConnectionError("unreachable"),
        MCPError(code=CONNECTION_CLOSED, message="SSE stream ended without a response"),
    ),
)
async def test_circuit_ejects_canary_then_allows_one_concurrent_recovery_attempt(outage: Exception) -> None:
    clock: Final = Clock()
    pool: Final = MCPLoadBalancer(
        "tools",
        MCPLoadBalancingConfig(
            upstreams=(MCPUpstream(url=_CANARY), MCPUpstream(url=_STABLE)),
            failure_threshold=1,
            cooldown_seconds=5,
        ),
        clock=clock,
    )
    trial_started: Final[asyncio.Future[str]] = asyncio.get_running_loop().create_future()
    finish_trial: Final = asyncio.Event()

    async def fail_canary(attempt: ReplicaAttempt) -> str:
        if attempt.url == _CANARY:
            raise outage
        return attempt.url

    async def recover_canary(attempt: ReplicaAttempt) -> str:
        trial_started.set_result(attempt.url)
        await finish_trial.wait()
        return attempt.url

    assert await pool.run(fail_canary) == _STABLE
    assert await pool.run(_selected) == _STABLE
    clock.now = 5
    trial: Final = asyncio.create_task(pool.run(recover_canary))
    assert await trial_started == _CANARY
    assert (await pool.run(_selected), await pool.run(_selected)) == (_STABLE, _STABLE)
    finish_trial.set()
    assert await trial == _CANARY
    assert await pool.run(_selected) == _CANARY


@pytest.mark.asyncio
async def test_active_probes_eject_then_restore_a_replica_without_request_failures() -> None:
    pool: Final = MCPLoadBalancer(
        "tools",
        MCPLoadBalancingConfig(upstreams=(MCPUpstream(url=_CANARY), MCPUpstream(url=_STABLE))),
    )

    async def unavailable(url: str) -> None:
        if url == _CANARY:
            raise ConnectionError("unreachable")

    async def recovered(url: str) -> None:
        return None

    await pool.probe_once(unavailable)
    assert (await pool.run(_selected), await pool.run(_selected)) == (_STABLE, _STABLE)
    await pool.probe_once(recovered)
    assert await pool.run(_selected) == _CANARY


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_stream", (False, True))
@pytest.mark.parametrize(
    ("failing_method", "expected_calls", "expected_result"),
    (
        ("initialize", ("stable.example.test",), {"n": 2}),
        ("tools/call", ("canary.example.test",), None),
    ),
)
async def test_tool_call_fails_over_only_before_the_tool_is_dispatched(
    failing_method: str,
    expected_calls: tuple[str, ...],
    expected_result: Mapping[str, object] | None,
    empty_stream: bool,
) -> None:
    methods: Final[queue.SimpleQueue[str]] = queue.SimpleQueue()
    tool_calls: Final[queue.SimpleQueue[str]] = queue.SimpleQueue()
    canary: Final = count_tool_upstream({"n": 1}, methods)
    stable: Final = count_tool_upstream({"n": 2}, methods)
    rpc_type: Final = TypeAdapter(dict[str, object])

    def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            rpc: Final = rpc_type.validate_json(request.content)
            if rpc["method"] == "tools/call":
                tool_calls.put(request.url.host)
            if request.url.host == "canary.example.test" and rpc["method"] == failing_method:
                if empty_stream:
                    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=b"")
                return httpx2.Response(503)
        return (canary if request.url.host == "canary.example.test" else stable)(request)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(upstream))
    await manager.load_servers_from_config(
        {
            "tools": {
                "load_balancing": {
                    "strategy": "weighted",
                    "upstreams": [{"url": _CANARY, "weight": 5}, {"url": _STABLE}],
                }
            }
        }
    )
    server: Final = manager.get_mcp_server_by_name("tools")
    assert server is not None
    result: Final = await manager._call_regular_mcp_tool(
        mcp_server=server,
        original_tool_name="count",
        arguments={},
        tasks=[],
        mcp_auth_header=None,
        mcp_server_auth_headers=None,
        oauth2_headers=None,
        raw_headers=None,
        proxy_logging_obj=None,
    )
    assert isinstance(result, CallToolResult)
    assert (result.is_error, result.structured_content) == (expected_result is None, expected_result)
    assert tuple(tool_calls.get_nowait() for _ in range(tool_calls.qsize())) == expected_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("replicated", (False, True))
async def test_yaml_server_lists_tools_after_a_retry_only_when_a_pool_is_configured(replicated: bool) -> None:
    count: Final = count_tool_upstream({"n": 2}, queue.SimpleQueue())

    def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.url.host == "canary.example.test":
            raise httpx2.ConnectError("unreachable", request=request)
        return count(request)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(upstream))
    await manager.load_servers_from_config(
        {"tools": {"load_balancing": {"upstreams": [{"url": _CANARY}, {"url": _STABLE}]}}}
        if replicated
        else {"tools": {"url": _STABLE, "transport": MCPTransport.http}}
    )
    server: Final = manager.get_mcp_server_by_name("tools")
    assert server is not None
    assert [tool.name for tool in await manager.get_tools_from_server(server, add_prefix=False)] == ["count"]
