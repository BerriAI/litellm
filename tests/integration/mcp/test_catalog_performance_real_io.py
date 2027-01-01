"""Loopback catalog timings with client and server SDK pinned together by uv.lock."""

import multiprocessing
import statistics
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib.metadata import version
from multiprocessing.connection import Connection
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import anyio
import pytest
from integration._support.mcp import mcp_peer
from integration._support.process import kill_stray_process
from litellm.mcp_client.client import MCPClient
from litellm.types.mcp import MCPTransport

Transport: TypeAlias = Literal["http", "sse"]
ROUNDS: Final = 6


def _method(call: Mapping[str, object]) -> str:
    body: Final = call["body"]
    assert isinstance(body, Mapping)
    method: Final = body["method"]
    assert isinstance(method, str)
    return method


def _serve(transport: Transport, channel: Connection) -> None:
    with channel, mcp_peer(transport) as peer:
        channel.send(peer.url)
        for _ in range(ROUNDS):
            if not channel.poll(45):
                raise TimeoutError("No catalog measurement received")
            channel.recv()
            calls: Final = Counter(_method(call) for call in peer.drain())
            channel.send(calls)


@contextmanager
def _catalog_server(transport: Transport) -> Iterator[tuple[str, Connection]]:
    context: Final = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process: Final = context.Process(target=_serve, args=(transport, child))
    with parent, child:
        process.start()
        child.close()
        try:
            assert parent.poll(20), "MCP server startup timed out"
            yield parent.recv(), parent
            process.join(10)
            assert process.exitcode == 0
        finally:
            if process.is_alive() and process.pid is not None:
                kill_stray_process(process.pid)
                process.join(5)
            process.close()


async def _measure_catalog(client: MCPClient, channel: Connection) -> tuple[float, Mapping[str, int]]:
    start: Final = time.perf_counter()
    tools: Final = await client.list_tools(raise_on_error=True)
    elapsed_ms: Final = (time.perf_counter() - start) * 1000
    assert sorted(tool.name for tool in tools) == ["add", "fail", "multiply"]
    channel.send("drain")
    assert channel.poll(5), "Missing MCP request counts"
    calls: Final = channel.recv()
    assert calls["tools/list"] == 1 and calls["tools/call"] == 0, calls
    return elapsed_ms, calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transport", "protocol"),
    [("http", "2025-11-25"), ("http", "2026-07-28"), ("sse", "2025-11-25")],
)
async def test_one_upstream_list_per_single_page_catalog(
    transport: Transport, protocol: Literal["2025-11-25", "2026-07-28"], request: pytest.FixtureRequest
) -> None:
    with _catalog_server(transport) as (url, channel):
        client: Final = MCPClient(
            server_url=url, transport_type=MCPTransport(transport), protocol_version=protocol, timeout=5
        )
        with anyio.fail_after(30):
            measurements: Final = tuple([await _measure_catalog(client, channel) for _ in range(ROUNDS)])

    samples: Final = tuple(sample for sample, _ in measurements)
    counts: Final[Mapping[str, int]] = MappingProxyType(
        sum((Counter(calls) for _, calls in measurements), Counter[str]())
    )

    metrics: Final = {
        "mcp": version("mcp"),
        "transport": transport,
        "protocol": protocol,
        "first_ms": round(samples[0], 2),
        "repeat_median_ms": round(statistics.median(samples[1:]), 2),
        "requests": dict(counts),
    }
    request.node.user_properties.extend(metrics.items())
    print(metrics)  # noqa: T201  # Show timings on local pytest -s runs without a JUnit report.
