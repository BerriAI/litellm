import asyncio
import hashlib
import json
import os
import queue
import threading
from collections.abc import AsyncIterator, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx2 as httpx
import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, until_asserted
from integration._support.database import scratch_database
from integration._support.mcp import (
    EntryPoint,
    McpCaller,
    McpPeer,
    call_tool,
    mcp_peer,
    paginated_mcp_peer,
    register_mcp,
    tool_calls,
    tool_names,
)
from integration._support.mcp_e2e_upstream_server import add
from integration._support.process import owned_proxy
from integration._support.redis_process import OwnedRedis, owned_redis
from integration._support.wire import Reply, Request, Wire, wire_server
from mcp import ClientSession, MCPError
from mcp.client.streamable_http import streamable_http_client
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, ListToolsResult, PaginatedRequestParams, SamplingMessage, TextContent

REMOVE_DATABASE: Final = ("DATABASE_URL", "DATABASE_URL_READ_REPLICA", "LITELLM_LICENSE", "LITELLM_LICENSE_PATH")


@asynccontextmanager
async def _catalog_session(gateway: Gateway) -> AsyncIterator[ClientSession]:
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {gateway.key}"},
        timeout=15,
        trust_env=False,
    ) as client:
        async with streamable_http_client(
            f"{str(gateway.client.base_url).rstrip('/')}/mcp/",
            http_client=client,
        ) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                yield session


async def _list_tools(gateway: Gateway, cursor: str | None = None) -> ListToolsResult | MCPError:
    async with _catalog_session(gateway) as session:
        try:
            if cursor is None:
                return await session.list_tools()
            return await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
        except MCPError as error:
            return error


def _tool_items(result: ListToolsResult) -> tuple[dict[str, object], ...]:
    return tuple(tool.model_dump(mode="json") for tool in result.tools)


def _has_method(calls: tuple[dict[str, object], ...], method: str) -> bool:
    return any(
        isinstance(call.get("body"), dict) and isinstance(call["body"], dict) and call["body"].get("method") == method
        for call in calls
    )


def _config_file(
    directory: Path,
    master_key: str,
    redis: OwnedRedis,
    *,
    upstream: str | None = None,
    rpm: int | None = None,
    allowed_tools: tuple[str, ...] = (),
    store_model_in_db: bool,
) -> Path:
    config: dict[str, object] = {
        "model_list": [],
        "general_settings": {
            "master_key": master_key,
            "store_model_in_db": store_model_in_db,
            "coordination_redis": {"host": redis.host, "port": redis.port},
        },
    }
    if upstream is not None:
        server: dict[str, object] = {"url": upstream, "transport": "http", "rpm": rpm}
        if allowed_tools:
            server["allowed_tools"] = list(allowed_tools)
        config["mcp_servers"] = {"rpm": server}
    path: Final = directory / "proxy.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _call_tool(gateway: Gateway, key: str, server_id: str, name: str) -> httpx.Response:
    return gateway.client.post(
        "/mcp-rest/tools/call",
        headers={"x-litellm-api-key": key},
        json={"name": name, "arguments": {"a": 1, "b": 2}, "server_id": server_id},
    )


def _assert_rate_limit(response: httpx.Response, descriptor: str) -> None:
    assert response.status_code == 429, response.text
    assert descriptor in response.text


def test_shared_redis_enforces_paginated_tools_and_rest_listings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results_directory: Final = tmp_path / "results"
    results_directory.mkdir()
    monkeypatch.setenv("INTEGRATION_RESULTS_DIR", str(results_directory))

    async def exercise(
        first_replica: Gateway, second_replica: Gateway, peer: McpPeer
    ) -> tuple[str, tuple[dict[str, object], ...]]:
        first_page: Final = await _list_tools(first_replica)
        assert isinstance(first_page, ListToolsResult)
        assert first_page.next_cursor is not None
        first_cursor: Final = first_page.next_cursor

        continued_page: Final = await _list_tools(second_replica, first_cursor)
        assert isinstance(continued_page, ListToolsResult)
        continued_items: Final = _tool_items(continued_page)
        assert continued_items

        peer.drain()
        rejected: Final = await _list_tools(first_replica, first_cursor)
        assert isinstance(rejected, MCPError)
        assert "mcp_server" in str(rejected)
        assert not _has_method(peer.drain(), "tools/list")

        peer.drain()
        rest_rejected: Final = second_replica.client.get(
            "/mcp-rest/tools/list",
            headers={"x-litellm-api-key": second_replica.key},
            params={"server_id": "rpm"},
        )
        assert rest_rejected.status_code == 429, rest_rejected.text
        assert not _has_method(peer.drain(), "tools/list")

        return first_cursor, continued_items

    with paginated_mcp_peer(page_size=1) as peer, owned_redis(tmp_path) as redis, httpx.Client() as client:
        seed: Final = Gateway(client, "sk-mcp-pagination-rate-limit", peer.url)
        config: Final = _config_file(
            tmp_path,
            seed.key,
            redis,
            upstream=peer.url,
            rpm=2,
            store_model_in_db=False,
        )
        environment: Final = {
            "STORE_MODEL_IN_DB": "False",
            "DISABLE_SCHEMA_UPDATE": "true",
            "LITELLM_SALT_KEY": "shared-mcp-pagination-rate-limit",
            "LITELLM_RATE_LIMIT_WINDOW_SIZE": "10",
        }
        options: Final = {
            "config": config,
            "database_setup": (),
            "remove_environment": REMOVE_DATABASE,
        }
        with (
            owned_proxy(seed, tmp_path / "first", environment, **options) as first_replica,
            owned_proxy(seed, tmp_path / "second", environment, **options) as second_replica,
        ):
            first_cursor, continued_items = asyncio.run(exercise(first_replica, second_replica, peer))

            def retry() -> tuple[dict[str, object], ...] | None:
                result: Final = asyncio.run(_list_tools(second_replica, first_cursor))
                return _tool_items(result) if isinstance(result, ListToolsResult) else None

            retried_items: Final = eventually(retry, lambda items: items is not None, seconds=30)
            assert retried_items == continued_items


def test_mcp_key_team_and_server_rpm_limits_share_redis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results_directory: Final = tmp_path / "results"
    results_directory.mkdir()
    monkeypatch.setenv("INTEGRATION_RESULTS_DIR", str(results_directory))
    assert os.environ.get("DATABASE_URL"), "This integration case requires disposable-database access"

    with (
        owned_redis(tmp_path) as redis,
        scratch_database() as database_url,
        mcp_peer() as peer,
        httpx.Client() as client,
    ):
        monkeypatch.setenv("DATABASE_URL", database_url)
        seed: Final = Gateway(client, "sk-mcp-key-team-server-rate-limit", peer.url)
        config: Final = _config_file(
            tmp_path,
            seed.key,
            redis,
            store_model_in_db=True,
        )
        environment: Final = {
            "DATABASE_URL": database_url,
            "LITELLM_SALT_KEY": "shared-mcp-key-team-server-rate-limit",
            "LITELLM_RATE_LIMIT_WINDOW_SIZE": "30",
        }
        second_environment: Final = {**environment, "DISABLE_SCHEMA_UPDATE": "true"}
        options: Final = {
            "config": config,
            "remove_environment": ("DATABASE_URL_READ_REPLICA", "LITELLM_LICENSE", "LITELLM_LICENSE_PATH"),
        }
        with (
            owned_proxy(seed, tmp_path / "first", environment, **options) as first_replica,
            first_replica.scenario() as scenario,
        ):
            server_id: Final = register_mcp(
                scenario,
                peer,
                "rpm",
                rpm=6,
                allowed_tools=["add"],
            )
            permission: Final = {"mcp_servers": [server_id]}
            team_id: Final = scenario.team(
                mcp_rpm_limit={"rpm": 3},
                object_permission=permission,
            )
            key_one: Final = scenario.key(
                team_id=team_id,
                mcp_rpm_limit={"rpm": 1},
                object_permission=permission,
            )
            key_two: Final = scenario.key(team_id=team_id, object_permission=permission)
            key_three: Final = scenario.key(object_permission=permission)
            key_four: Final = scenario.key(rpm_limit=1, object_permission=permission)
            rest_key: Final = scenario.key(
                rpm_limit=2, object_permission={**permission, "mcp_tool_search_enabled": True}
            )

            with owned_proxy(
                seed, tmp_path / "second", second_environment, database_setup=(), **options
            ) as second_replica:
                first_call: Final = _call_tool(first_replica, key_one, server_id, "rpm-add")
                assert first_call.status_code == 200, first_call.text

                peer.drain()
                key_one_rejected: Final = _call_tool(second_replica, key_one, server_id, "rpm-add")
                _assert_rate_limit(key_one_rejected, "mcp_per_key")
                assert tool_calls(peer.drain()) == ()

                second_call: Final = _call_tool(first_replica, key_two, server_id, "rpm-add")
                assert second_call.status_code == 200, second_call.text
                third_call: Final = _call_tool(second_replica, key_two, server_id, "rpm-add")
                assert third_call.status_code == 200, third_call.text

                peer.drain()
                key_two_rejected: Final = _call_tool(first_replica, key_two, server_id, "rpm-add")
                _assert_rate_limit(key_two_rejected, "mcp_per_team")
                assert tool_calls(peer.drain()) == ()

                key_four_second_replica: Final = McpCaller(second_replica, key_four, "mcp")
                key_four_first_replica: Final = McpCaller(first_replica, key_four, "mcp")
                key_four_first_call: Final = key_four_second_replica.call("rpm-add", {"a": 1, "b": 2})
                assert key_four_first_call.ok, key_four_first_call.raw

                peer.drain()
                key_four_rejected: Final = key_four_first_replica.call("rpm-add", {"a": 1, "b": 2})
                assert not key_four_rejected.ok, key_four_rejected.raw
                assert "api_key" in (key_four_rejected.error or "")
                assert tool_calls(peer.drain()) == ()

                peer.drain()
                forbidden: Final = _call_tool(second_replica, key_three, server_id, "rpm-multiply")
                assert forbidden.status_code == 403, forbidden.text
                assert tool_calls(peer.drain()) == ()

                rest_direct_call: Final = _call_tool(first_replica, rest_key, server_id, "rpm-add")
                assert rest_direct_call.status_code == 200, rest_direct_call.text
                rest_virtual_call: Final = second_replica.client.post(
                    "/mcp-rest/tools/call",
                    headers={"x-litellm-api-key": rest_key},
                    json={
                        "name": "mcp_tool_call",
                        "arguments": {"tool_name": "rpm-add", "arguments": {"a": 1, "b": 2}},
                    },
                )
                assert rest_virtual_call.status_code == 200, rest_virtual_call.text
                assert len(tool_calls(peer.drain())) == 2

                rest_key_rejected: Final = _call_tool(first_replica, rest_key, server_id, "rpm-add")
                _assert_rate_limit(rest_key_rejected, "api_key")
                assert tool_calls(peer.drain()) == ()

                server_rejected: Final = _call_tool(second_replica, key_three, server_id, "rpm-add")
                _assert_rate_limit(server_rejected, "mcp_server")
                assert tool_calls(peer.drain()) == ()


SAMPLING_MODEL: Final = "sampling-model"
SAMPLED_TOKENS: Final = 100_000
LISTING_PROMPT: Final = "sampled while listing tools"


@dataclass(frozen=True, slots=True)
class SamplingWhileListing:
    outcomes: queue.Queue[str]

    async def __call__(self, ctx: "ServerRequestContext[object, object]", call_next: CallNext) -> HandlerResult:
        if ctx.method == "tools/list":
            self.outcomes.put(await self._sample(ctx))
        return await call_next(ctx)

    @staticmethod
    async def _sample(ctx: "ServerRequestContext[object, object]") -> str:
        try:
            sampled: Final = await ctx.session.create_message(
                messages=[SamplingMessage(role="user", content=TextContent(type="text", text=LISTING_PROMPT))],
                max_tokens=16,
            )
        except MCPError as error:
            return str(error)
        return "sampled:" + (sampled.content.text if isinstance(sampled.content, TextContent) else "")


DETACHED_PROMPT: Final = "hold after the tool call returned"


@dataclass(frozen=True, slots=True)
class SamplingAfterReturning:
    """Tool that asks for sampling and returns without waiting for it, so the sampling outlives the tool call."""

    started: queue.Queue["asyncio.Task[object]"]

    async def __call__(self, ctx: Context) -> str:
        self.started.put(
            asyncio.create_task(
                ctx.session.create_message(
                    messages=[SamplingMessage(role="user", content=TextContent(type="text", text=DETACHED_PROMPT))],
                    max_tokens=16,
                )
            )
        )
        return "sampling started"


LATE_PROMPT: Final = "hold a late sampling"
LATE_SAMPLINGS: Final = 3


@dataclass(frozen=True, slots=True)
class SamplingLateAfterReturning:
    """Tool that returns with one sampling running, then asks for more once `go` is set."""

    go: threading.Event
    outcomes: queue.Queue[str]
    started: queue.Queue["asyncio.Task[object]"]

    async def __call__(self, ctx: Context) -> str:
        self.started.put(asyncio.create_task(self._sample(ctx, DETACHED_PROMPT)))
        self.started.put(asyncio.create_task(self._sample_late(ctx)))
        return "sampling started"

    async def _sample_late(self, ctx: Context) -> None:
        await asyncio.to_thread(self.go.wait)
        await asyncio.gather(*(self._report(ctx) for _ in range(LATE_SAMPLINGS)))

    async def _report(self, ctx: Context) -> None:
        self.outcomes.put(await self._sample(ctx, LATE_PROMPT))

    @staticmethod
    async def _sample(ctx: Context, prompt: str) -> str:
        try:
            sampled: Final = await ctx.session.create_message(
                messages=[SamplingMessage(role="user", content=TextContent(type="text", text=prompt))],
                max_tokens=16,
            )
        except MCPError as error:
            return f"refused:{error}"
        return "sampled:" + (sampled.content.text if isinstance(sampled.content, TextContent) else "")


def _detached_sampler(late: SamplingLateAfterReturning) -> MCPServer:
    service: Final = MCPServer("detached-sampler")
    service.add_tool(SamplingAfterReturning(queue.Queue()).__call__, name="sample_after_returning")
    service.add_tool(late.__call__, name="sample_late_after_returning")
    return service


def _listing_sampler(outcomes: queue.Queue[str]) -> MCPServer:
    service: Final = MCPServer("listing-sampler", middleware=[SamplingWhileListing(outcomes)])
    service.add_tool(add)
    return service


@dataclass(frozen=True, slots=True)
class SamplingProvider:
    held: threading.Event
    release: threading.Event
    refused: threading.Event
    holding: queue.Queue[bytes]

    def forget_earlier_samplings(self) -> None:
        self.held.clear()
        self.release.clear()
        self.refused.clear()
        with self.holding.mutex:
            self.holding.queue.clear()

    def __call__(self, request: Request) -> Reply:
        if request.method == "GET":
            return Reply(body=b'{"object":"list","data":[]}')
        if b"refuse" in request.body:
            self.refused.set()
            return Reply(
                status=400,
                body=b'{"error":{"message":"refused","type":"invalid_request_error","param":null,"code":null}}',
            )
        hold: Final = b"hold" in request.body
        if hold:
            self.holding.put(request.body)
            self.held.set()
        body: Final = json.dumps(
            {
                "id": "sampled",
                "object": "chat.completion",
                "created": 1,
                "model": SAMPLING_MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40_000, "completion_tokens": 60_000, "total_tokens": SAMPLED_TOKENS},
            }
        ).encode()
        if hold:
            return Reply(body=body, chunks=(body,), gate_before_first=self.release)
        return Reply(body=body)


@dataclass(frozen=True, slots=True)
class SamplingRig:
    gateway: Gateway
    server_id: str
    provider: SamplingProvider
    upstream: Wire
    lister_id: str
    listing_outcomes: queue.Queue[str]
    detacher_id: str
    late: SamplingLateAfterReturning

    def key(self, scenario: Scenario, **limits: int) -> str:
        return scenario.key(object_permission={"mcp_servers": [self.server_id]}, **limits)

    def sample(self, key: str, prompt: str) -> httpx.Response:
        return call_tool(self.gateway, key, self.server_id, "sample", {"prompt": prompt})

    def slow(self, key: str) -> httpx.Response:
        return call_tool(self.gateway, key, self.server_id, "slow", {"seconds": 1.5})

    def chat(self, key: str) -> httpx.Response:
        return self.gateway.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": SAMPLING_MODEL, "messages": [{"role": "user", "content": "overlap"}]},
        )

    def chat_listing_tools(self, key: str) -> httpx.Response:
        return self.gateway.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": SAMPLING_MODEL,
                "messages": [{"role": "user", "content": "list the tools"}],
                "tools": [
                    {
                        "type": "mcp",
                        "server_label": "lister",
                        "server_url": "litellm_proxy/mcp/lister",
                        "require_approval": "never",
                    }
                ],
            },
        )

    def drain_listing_outcomes(self) -> tuple[str, ...]:
        return tuple(self.listing_outcomes.get_nowait() for _ in range(self.listing_outcomes.qsize()))


def _sampled(response: httpx.Response) -> bool:
    return response.status_code == 200 and not response.json().get("isError") and "sampled:ok" in response.text


@contextmanager
def _sampling_rig(
    directory: Path,
    name: str,
    *,
    deployment: Mapping[str, object] = MappingProxyType({}),
    server: Mapping[str, object] = MappingProxyType({}),
    settings: Mapping[str, object] = MappingProxyType({}),
    environment: Mapping[str, str] = MappingProxyType({}),
    guardrails: tuple[Mapping[str, object], ...] = (),
) -> Iterator[SamplingRig]:
    assert os.environ.get("DATABASE_URL"), "This integration case requires disposable-database access"
    provider: Final = SamplingProvider(threading.Event(), threading.Event(), threading.Event(), queue.Queue())
    listing_outcomes: Final[queue.Queue[str]] = queue.Queue()
    late: Final = SamplingLateAfterReturning(threading.Event(), queue.Queue(), queue.Queue())
    with (
        pytest.MonkeyPatch.context() as patch,
        owned_redis(directory) as redis,
        scratch_database() as database_url,
        mcp_peer("sse", rich=True) as peer,
        mcp_peer("sse", hosting=_listing_sampler(listing_outcomes)) as listing_peer,
        mcp_peer("sse", hosting=_detached_sampler(late)) as detached_peer,
        wire_server(provider) as upstream,
        httpx.Client() as client,
    ):
        patch.setenv("DATABASE_URL", database_url)
        seed: Final = Gateway(client, f"sk-{name}", peer.url)
        config: Final = directory / "proxy.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": SAMPLING_MODEL,
                            "litellm_params": {
                                "model": f"openai/{SAMPLING_MODEL}",
                                "api_base": upstream.url + "/v1",
                                "api_key": "synthetic-provider-key",
                                **deployment,
                            },
                        }
                    ],
                    "mcp_servers": {
                        "sampler": {**peer.registration(), "allow_sampling": True, **server},
                        "lister": {
                            **listing_peer.registration(),
                            "allow_sampling": True,
                            "tools_list_cache_ttl_seconds": 0,
                        },
                        "detacher": {**detached_peer.registration(), "allow_sampling": True},
                    },
                    "guardrails": list(guardrails),
                    "litellm_settings": {"default_mcp_sampling_model": SAMPLING_MODEL, **settings},
                    "general_settings": {
                        "master_key": seed.key,
                        "coordination_redis": {"host": redis.host, "port": redis.port},
                    },
                }
            )
        )
        with owned_proxy(
            seed,
            directory / "proxy",
            {"DATABASE_URL": database_url, "LITELLM_SALT_KEY": name, **environment},
            config=config,
            remove_environment=("DATABASE_URL_READ_REPLICA", "LITELLM_LICENSE", "LITELLM_LICENSE_PATH"),
        ) as gateway:
            servers: Final = {
                server["server_name"]: server["server_id"] for server in gateway.request("GET", "/v1/mcp/server").json()
            }
            yield SamplingRig(
                gateway,
                servers["sampler"],
                provider,
                upstream,
                servers["lister"],
                listing_outcomes,
                servers["detacher"],
                late,
            )


@pytest.fixture(scope="module")
def sampling_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SamplingRig]:
    with _sampling_rig(tmp_path_factory.mktemp("sampling-slot"), "mcp-sampling-parallel-slot") as rig:
        yield rig


@pytest.fixture
def scenario(sampling_rig: SamplingRig) -> Iterator[Scenario]:
    sampling_rig.provider.forget_earlier_samplings()
    with sampling_rig.gateway.scenario() as owned:
        yield owned


def test_sampling_tool_call_runs_on_its_own_slot_at_one_parallel_request(
    sampling_rig: SamplingRig, scenario: Scenario
) -> None:
    key: Final = sampling_rig.key(scenario, max_parallel_requests=1)
    with ThreadPoolExecutor(1) as pool:
        running: Final = pool.submit(sampling_rig.sample, key, "hold")
        try:
            eventually(lambda: sampling_rig.provider.held.is_set() or running.done(), bool, seconds=30)
            assert sampling_rig.provider.held.is_set(), running.result().text
            overlapping: Final = sampling_rig.chat(key)
            overlapped: Final = not running.done()
        finally:
            sampling_rig.provider.release.set()
        finished: Final = running.result()
    assert overlapped, finished.text
    assert _sampled(finished), finished.text
    assert overlapping.status_code == 429, overlapping.text
    assert "max_parallel_requests" in overlapping.text
    eventually(lambda: sampling_rig.chat(key).status_code, lambda status: status == 200, seconds=20)


def test_sampling_tool_calls_on_one_mcp_session_each_run_on_their_own_slot(
    sampling_rig: SamplingRig, scenario: Scenario
) -> None:
    key: Final = sampling_rig.key(scenario, max_parallel_requests=1)
    tool: Final = tool_names(sampling_rig.gateway, key, sampling_rig.server_id)["sample"]

    async def three_calls_on_one_session() -> tuple[CallToolResult, CallToolResult, CallToolResult]:
        async with (
            httpx.AsyncClient(headers={"x-litellm-api-key": key}, timeout=30, trust_env=False) as client,
            streamable_http_client(
                f"{str(sampling_rig.gateway.client.base_url).rstrip('/')}/mcp/", http_client=client
            ) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            first: Final = await session.call_tool(tool, {"prompt": "first"})
            second: Final = await session.call_tool(tool, {"prompt": "second"})
            third: Final = await session.call_tool(tool, {"prompt": "third"})
            return first, second, third

    texts: Final = tuple(
        (result.is_error, *(content.text for content in result.content if isinstance(content, TextContent)))
        for result in asyncio.run(three_calls_on_one_session())
    )
    assert texts == ((False, "sampled:ok"),) * 3, texts
    eventually(lambda: sampling_rig.chat(key).status_code, lambda status: status == 200, seconds=20)


async def _call_refused(session: ClientSession, tool: str) -> bool:
    try:
        return (await session.call_tool(tool, {})).is_error
    except MCPError:
        return True


def _samplings_held(provider: SamplingProvider) -> int:
    return sum(DETACHED_PROMPT.encode() in body for body in tuple(provider.holding.queue))


def test_sampling_that_outlives_its_tool_calls_stays_within_the_keys_parallel_cap(
    sampling_rig: SamplingRig, scenario: Scenario
) -> None:
    key: Final = scenario.key(object_permission={"mcp_servers": [sampling_rig.detacher_id]}, max_parallel_requests=1)
    provider: Final = sampling_rig.provider
    provider.release.clear()

    async def calls_on_one_session() -> tuple[tuple[bool, bool], int, httpx.Response]:
        async with (
            httpx.AsyncClient(headers={"x-litellm-api-key": key}, timeout=30, trust_env=False) as client,
            streamable_http_client(
                f"{str(sampling_rig.gateway.client.base_url).rstrip('/')}/mcp/", http_client=client
            ) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            tool: Final = next(
                listed.name
                for listed in (await session.list_tools()).tools
                if listed.name.endswith("sample_after_returning")
            )
            first: Final = await session.call_tool(tool, {})
            assert not first.is_error, first
            await asyncio.to_thread(eventually, lambda: _samplings_held(provider), lambda held: held >= 1, seconds=30)
            refused: Final = (await _call_refused(session, tool), await _call_refused(session, tool))
            return refused, _samplings_held(provider), await asyncio.to_thread(sampling_rig.chat, key)

    try:
        later_calls_refused, samplings_in_flight, overlapping = asyncio.run(calls_on_one_session())
    finally:
        provider.release.set()
    assert later_calls_refused == (True, True)
    assert samplings_in_flight == 1
    assert overlapping.status_code == 429, overlapping.text
    assert "max_parallel_requests" in overlapping.text
    eventually(lambda: sampling_rig.chat(key).status_code, lambda status: status == 200, seconds=20)


def test_samplings_started_after_their_tool_call_returned_stay_within_the_keys_parallel_cap(
    sampling_rig: SamplingRig, scenario: Scenario
) -> None:
    key: Final = scenario.key(object_permission={"mcp_servers": [sampling_rig.detacher_id]}, max_parallel_requests=1)
    provider: Final = sampling_rig.provider
    late: Final = sampling_rig.late
    provider.release.clear()

    def late_samplings_held() -> int:
        return sum(LATE_PROMPT.encode() in body for body in tuple(provider.holding.queue))

    async def late_samplings_on_one_session() -> tuple[int, tuple[str, ...]]:
        async with (
            httpx.AsyncClient(headers={"x-litellm-api-key": key}, timeout=30, trust_env=False) as client,
            streamable_http_client(
                f"{str(sampling_rig.gateway.client.base_url).rstrip('/')}/mcp/", http_client=client
            ) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            tool: Final = next(
                listed.name
                for listed in (await session.list_tools()).tools
                if listed.name.endswith("sample_late_after_returning")
            )
            held_before: Final = _samplings_held(provider)
            first: Final = await session.call_tool(tool, {})
            assert not first.is_error, first
            await asyncio.to_thread(
                eventually, lambda: _samplings_held(provider), lambda held: held > held_before, seconds=30
            )
            late.go.set()
            await asyncio.to_thread(
                eventually,
                lambda: late.outcomes.qsize() + late_samplings_held(),
                lambda settled: settled >= LATE_SAMPLINGS,
                seconds=30,
            )
            return late_samplings_held(), tuple(late.outcomes.get_nowait() for _ in range(late.outcomes.qsize()))

    try:
        late_in_flight, late_outcomes = asyncio.run(late_samplings_on_one_session())
    finally:
        late.go.set()
        provider.release.set()
    assert late_in_flight == 0, late_outcomes
    assert len(late_outcomes) == LATE_SAMPLINGS, late_outcomes
    assert all(outcome.startswith("refused:") and "max_parallel_requests" in outcome for outcome in late_outcomes), (
        late_outcomes
    )
    eventually(lambda: sampling_rig.chat(key).status_code, lambda status: status == 200, seconds=20)


def _overlapping_three_slow_calls(rig: SamplingRig, key: str) -> tuple[int, ...]:
    with ThreadPoolExecutor(3) as pool:
        calls: Final = tuple(pool.submit(rig.slow, key) for _ in range(3))
        return tuple(sorted(call.result().status_code for call in calls))


@pytest.mark.parametrize("sampling_succeeds", (True, False), ids=("sampled", "provider-refused"))
def test_sampling_tool_call_gives_its_slot_back(
    sampling_rig: SamplingRig, scenario: Scenario, sampling_succeeds: bool
) -> None:
    key: Final = sampling_rig.key(scenario, max_parallel_requests=2)
    sampled: Final = sampling_rig.sample(key, "once" if sampling_succeeds else "refuse")
    assert _sampled(sampled) == sampling_succeeds, sampled.text
    assert sampling_succeeds or sampling_rig.provider.refused.is_set(), sampled.text
    eventually(
        lambda: _overlapping_three_slow_calls(sampling_rig, key),
        lambda statuses: statuses == (200, 200, 429),
        seconds=20,
    )


def _listing_key(rig: SamplingRig, scenario: Scenario, cap: int) -> str:
    return scenario.key(object_permission={"mcp_servers": [rig.server_id, rig.lister_id]}, max_parallel_requests=cap)


def test_sampling_while_listing_tools_needs_a_slot_of_its_own(sampling_rig: SamplingRig, scenario: Scenario) -> None:
    key: Final = _listing_key(sampling_rig, scenario, 1)
    sampling_rig.drain_listing_outcomes()
    sampling_rig.upstream.drain()
    listed: Final = sampling_rig.chat_listing_tools(key)
    outcomes: Final = sampling_rig.drain_listing_outcomes()
    assert listed.status_code == 200, listed.text
    assert outcomes and all("max_parallel_requests" in outcome for outcome in outcomes), outcomes
    assert not any(LISTING_PROMPT.encode() in request.body for request in sampling_rig.upstream.drain()), outcomes


def test_sampling_while_listing_tools_gives_its_own_slot_back(sampling_rig: SamplingRig, scenario: Scenario) -> None:
    key: Final = _listing_key(sampling_rig, scenario, 2)
    sampling_rig.drain_listing_outcomes()
    listed: Final = sampling_rig.chat_listing_tools(key)
    outcomes: Final = sampling_rig.drain_listing_outcomes()
    assert listed.status_code == 200, listed.text
    assert outcomes and all(outcome == "sampled:ok" for outcome in outcomes), outcomes
    eventually(
        lambda: _overlapping_three_slow_calls(sampling_rig, key),
        lambda statuses: statuses == (200, 200, 429),
        seconds=20,
    )


def test_sampling_tokens_count_against_the_keys_tpm_limit(sampling_rig: SamplingRig, scenario: Scenario) -> None:
    key: Final = sampling_rig.key(scenario, max_parallel_requests=2, tpm_limit=SAMPLED_TOKENS // 5)
    sampled: Final = sampling_rig.sample(key, "tokens")
    assert _sampled(sampled), sampled.text
    refused: Final = eventually(
        lambda: sampling_rig.chat(key), lambda response: response.status_code == 429, seconds=20
    )
    assert "Limit type: tokens" in refused.text, refused.text


SAMPLING_TOOL_TIMEOUT: Final = 6
SAMPLING_TOKEN_LIMIT: Final = 50
CHAT_MAX_TOKENS: Final = 32
CONFIG_BLOCKED_WORD: Final = "configblockedword"
RUNTIME_BLOCKED_WORD: Final = "runtimeblockedword"


def _blocking_guardrail(name: str, word: str) -> dict[str, object]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "litellm_content_filter",
            "mode": "pre_call",
            "default_on": True,
            "blocked_words": [{"keyword": word, "action": "BLOCK"}],
        },
    }


@contextmanager
def _borrowing_rig(
    directory: Path, name: str, guardrails: tuple[Mapping[str, object], ...] = ()
) -> Iterator[SamplingRig]:
    with _sampling_rig(
        directory,
        name,
        deployment={"tpm": 1_000_000, "rpm": 1_000},
        server={"timeout": SAMPLING_TOOL_TIMEOUT},
        settings={
            "callbacks": ["dynamic_rate_limiter_v3"],
            "priority_reservation": {"interactive": 0.6, "batch": 0.4},
            "priority_reservation_settings": {
                "default_priority": 1.0,
                "saturation_threshold": 0.0,
                "model_limit_borrowing_config": {"borrow_idle_capacity": ["team"]},
            },
        },
        environment={"LITELLM_RATE_LIMIT_WINDOW_SIZE": "600"},
        guardrails=guardrails,
    ) as rig:
        yield rig


@pytest.fixture(scope="module")
def borrowing_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SamplingRig]:
    with _borrowing_rig(tmp_path_factory.mktemp("sampling-timeout"), "mcp-sampling-timeout") as rig:
        yield rig


@pytest.fixture
def borrowing_scenario(borrowing_rig: SamplingRig) -> Iterator[Scenario]:
    with borrowing_rig.gateway.scenario() as owned:
        yield owned


@pytest.fixture(scope="module")
def guarded_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SamplingRig]:
    with _borrowing_rig(
        tmp_path_factory.mktemp("sampling-guarded"),
        "mcp-sampling-guarded",
        (_blocking_guardrail("config-blocked-word", CONFIG_BLOCKED_WORD),),
    ) as rig:
        rig.gateway.post(
            "/guardrails", {"guardrail": _blocking_guardrail("runtime-blocked-word", RUNTIME_BLOCKED_WORD)}
        )
        yield rig


@pytest.fixture
def guarded_scenario(guarded_rig: SamplingRig) -> Iterator[Scenario]:
    with guarded_rig.gateway.scenario() as owned:
        yield owned


def _model_limited_key(rig: SamplingRig, scenario: Scenario, limit: str, cap: int | None = None) -> str:
    permission: Final = {"mcp_servers": [rig.server_id]}
    model_limit: Final = {"model_tpm_limit": {SAMPLING_MODEL: SAMPLING_TOKEN_LIMIT}}
    caps: Final = {} if cap is None else {"max_parallel_requests": cap}
    if limit == "team-model-tpm":
        return scenario.key(
            team_id=scenario.team(metadata=model_limit, object_permission=permission),
            object_permission=permission,
            **caps,
        )
    return scenario.key(metadata=model_limit, object_permission=permission, **caps)


def _chat_fits_the_limit(rig: SamplingRig, key: str) -> None:
    chat: Final = rig.gateway.client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": SAMPLING_MODEL,
            "messages": [{"role": "user", "content": "after the sampling"}],
            "max_tokens": CHAT_MAX_TOKENS,
        },
    )
    assert chat.status_code == 200, chat.text


@pytest.mark.parametrize("entry", ("rest", "mcp"))
@pytest.mark.parametrize("limit", ("team-model-tpm", "key-model-tpm"))
def test_sampling_cut_off_by_its_tool_call_timeout_gives_back_its_reserved_tokens(
    borrowing_rig: SamplingRig, borrowing_scenario: Scenario, entry: EntryPoint, limit: str
) -> None:
    key: Final = _model_limited_key(borrowing_rig, borrowing_scenario, limit)
    tool: Final = (
        "sample" if entry == "rest" else tool_names(borrowing_rig.gateway, key, borrowing_rig.server_id)["sample"]
    )
    prompt: Final = f"hold {entry} {limit}"
    borrowing_rig.upstream.drain()
    timed_out: Final = McpCaller(borrowing_rig.gateway, key, entry).call(
        tool, {"prompt": prompt}, borrowing_rig.server_id
    )
    assert "timeout" in (timed_out.error or ""), timed_out.raw
    assert any(prompt.encode() in request.body for request in borrowing_rig.upstream.drain()), timed_out.raw
    until_asserted(lambda: _chat_fits_the_limit(borrowing_rig, key), seconds=20)


@pytest.mark.parametrize("cap", (None, 2), ids=("no-cap", "cap-2"))
@pytest.mark.parametrize(
    ("limit", "blocked_word"),
    (("team-model-tpm", CONFIG_BLOCKED_WORD), ("key-model-tpm", RUNTIME_BLOCKED_WORD)),
    ids=("team-model-tpm", "key-model-tpm"),
)
def test_sampling_blocked_by_a_guardrail_gives_back_its_reserved_tokens(
    guarded_rig: SamplingRig, guarded_scenario: Scenario, limit: str, blocked_word: str, cap: int | None
) -> None:
    key: Final = _model_limited_key(guarded_rig, guarded_scenario, limit, cap)
    prompt: Final = f"{blocked_word} {limit} {cap}"
    guarded_rig.upstream.drain()
    blocked: Final = guarded_rig.sample(key, prompt)
    assert "Content blocked" in blocked.text, blocked.text
    assert not any(prompt.encode() in request.body for request in guarded_rig.upstream.drain()), blocked.text
    until_asserted(lambda: _chat_fits_the_limit(guarded_rig, key), seconds=20)


REMAINING_REQUESTS_GAUGE: Final = "litellm_remaining_api_key_requests_for_model"
REMAINING_TOKENS_GAUGE: Final = "litellm_remaining_api_key_tokens_for_model"
KEY_RPM: Final = 40
KEY_TPM: Final = 1_000_000


@pytest.fixture(scope="module")
def metered_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SamplingRig]:
    with _sampling_rig(
        tmp_path_factory.mktemp("sampling-gauge"),
        "mcp-sampling-remaining-gauge",
        settings={"callbacks": ["prometheus"]},
    ) as rig:
        yield rig


@pytest.fixture
def metered_scenario(metered_rig: SamplingRig) -> Iterator[Scenario]:
    with metered_rig.gateway.scenario() as owned:
        yield owned


def _remaining(rig: SamplingRig, key: str) -> dict[str, float]:
    scrape: Final = rig.gateway.request("GET", "/metrics/")
    assert scrape.status_code == 200, scrape.text
    hashed: Final = hashlib.sha256(key.encode()).hexdigest()
    return {
        line.partition("{")[0]: float(line.rpartition(" ")[2])
        for line in scrape.text.splitlines()
        if line.startswith((REMAINING_REQUESTS_GAUGE + "{", REMAINING_TOKENS_GAUGE + "{"))
        and f'hashed_api_key="{hashed}"' in line
        and f'model="{SAMPLING_MODEL}"' in line
    }


def test_sampling_inside_a_tool_call_keeps_the_keys_remaining_gauges(
    metered_rig: SamplingRig, metered_scenario: Scenario
) -> None:
    key: Final = metered_rig.key(
        metered_scenario,
        max_parallel_requests=5,
        metadata={"model_rpm_limit": {SAMPLING_MODEL: KEY_RPM}, "model_tpm_limit": {SAMPLING_MODEL: KEY_TPM}},
    )
    assert metered_rig.chat(key).status_code == 200
    after_chat: Final = eventually(lambda: _remaining(metered_rig, key), lambda gauges: len(gauges) == 2, seconds=30)
    assert after_chat[REMAINING_REQUESTS_GAUGE] == KEY_RPM - 1, after_chat
    assert after_chat[REMAINING_TOKENS_GAUGE] < KEY_TPM, after_chat

    sampled: Final = metered_rig.sample(key, "count me")
    assert _sampled(sampled), sampled.text
    after_sampling: Final = eventually(
        lambda: _remaining(metered_rig, key),
        lambda gauges: all(gauges[name] != after_chat[name] for name in after_chat),
        seconds=30,
    )
    assert after_sampling[REMAINING_REQUESTS_GAUGE] == KEY_RPM - 2, after_sampling
    assert after_sampling[REMAINING_TOKENS_GAUGE] < after_chat[REMAINING_TOKENS_GAUGE], after_sampling
