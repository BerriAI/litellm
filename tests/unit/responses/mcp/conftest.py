import asyncio
import importlib
from collections.abc import Awaitable, Callable, Sequence
from typing import Final
from unittest.mock import AsyncMock

import pytest
from fakeredis import FakeRedis, FakeServer
from fakeredis.aioredis import FakeRedis as AsyncFakeRedis

import litellm
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES, in_memory_cache_obj
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler


@pytest.fixture(scope="module", autouse=True)
def import_mcp_server_before_manager_doubles() -> None:
    importlib.import_module("litellm.proxy.mcp_server.server")


@pytest.fixture(params=["local", "redis"])
def response_cache(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> litellm.Cache:
    if request.param == "redis":
        in_memory_cache_obj.flush_cache()
        server: Final = FakeServer()
        monkeypatch.setattr("litellm._redis.get_redis_client", lambda **_: FakeRedis(server=server))
        monkeypatch.setattr("litellm._redis.get_redis_async_client", lambda **_: AsyncFakeRedis(server=server))
    cache: Final = (
        litellm.Cache(type="local")
        if request.param == "local"
        else litellm.Cache(type="redis", host="127.0.0.1", port="6379")
    )
    monkeypatch.setattr(litellm, "cache", cache)
    return cache


async def _settle_cache_writes() -> None:
    for _ in range(50):
        await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    await asyncio.wait_for(asyncio.gather(*_PENDING_CACHE_WRITES), timeout=10)


@pytest.fixture
def cache_writes_settled() -> Callable[[], Awaitable[None]]:
    return _settle_cache_writes


@pytest.fixture
def echo_tool_run_after_the_round_is_cached() -> AsyncMock:
    async def run_echo(*, tool_calls: Sequence[object], **_: object) -> list[dict[str, str]]:
        await _settle_cache_writes()
        details: Final = [LiteLLM_Proxy_MCP_Handler.extract_tool_call_details(call) for call in tool_calls]
        return [{"tool_call_id": call_id or "", "result": "PING", "name": name or ""} for name, _, call_id in details]

    return AsyncMock(side_effect=run_echo)
