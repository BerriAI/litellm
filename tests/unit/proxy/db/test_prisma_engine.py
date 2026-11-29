import asyncio
import inspect
import json
from datetime import timedelta
from typing import Final, NoReturn
from types import MappingProxyType
from unittest.mock import MagicMock

import pytest
from prisma import Prisma
from prisma.engine.errors import EngineConnectionError
from prisma.engine.query import QueryEngine

from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.db.prisma_engine import (
    _connect_when_listening,
    _engine_http_options,
    _listening_url,
)


@pytest.mark.parametrize(
    ("line", "expected"),
    (
        (
            b'{"target":"query_engine::server","fields":{"ip":"127.0.0.1","port":"31415",'
            b'"message":"Started query engine http server on http://127.0.0.1:31415"}}',
            "http://127.0.0.1:31415",
        ),
        (b"", None),
        (b"query-engine version", None),
        (b'{"target":"query_engine","fields":{"message":"PANIC","reason":"Address already in use"}}', None),
        (
            b'{"target":"other","fields":{"ip":"127.0.0.1","port":"31415",'
            b'"message":"Started query engine http server on http://127.0.0.1:31415"}}',
            None,
        ),
        (
            b'{"target":"query_engine::server","fields":{"ip":"0.0.0.0","port":"31415",'
            b'"message":"Started query engine http server on http://0.0.0.0:31415"}}',
            None,
        ),
        (
            b'{"target":"query_engine::server","fields":{"ip":"127.0.0.1","port":"0",'
            b'"message":"Started query engine http server on http://127.0.0.1:0"}}',
            None,
        ),
        (
            b'{"target":"query_engine::server","fields":{"ip":"127.0.0.1","port":"65536",'
            b'"message":"Started query engine http server on http://127.0.0.1:65536"}}',
            None,
        ),
        (
            b'{"target":"query_engine::server","fields":{"ip":"127.0.0.1","port":"31415",'
            b'"message":"Other server event"}}',
            None,
        ),
    ),
)
def test_listening_url_only_accepts_an_engine_listening_event(line: bytes, expected: str | None) -> None:
    assert _listening_url(line) == expected


@pytest.mark.asyncio
async def test_connect_when_listening_resolves_on_address() -> None:
    """_connect_when_listening returns 'connected' when the engine publishes an address."""
    loop: Final = asyncio.get_running_loop()
    ready: Final[asyncio.Future[str | None]] = loop.create_future()
    ready.set_result("http://127.0.0.1:31415")
    connected_to: list[str] = []

    async def connect(address: str) -> None:
        connected_to.append(address)

    result = await _connect_when_listening(ready, connect, timedelta(seconds=5))
    assert result == "connected"
    assert connected_to == ["http://127.0.0.1:31415"]


@pytest.mark.asyncio
async def test_connect_when_listening_returns_exited_when_engine_exits_early() -> None:
    """_connect_when_listening returns 'exited' when the engine closes stdout without publishing."""
    loop: Final = asyncio.get_running_loop()
    ready: Final[asyncio.Future[str | None]] = loop.create_future()
    ready.set_result(None)

    async def connect(address: str) -> None:
        pass  # pragma: no cover

    result = await _connect_when_listening(ready, connect, timedelta(seconds=5))
    assert result == "exited"


@pytest.mark.asyncio
async def test_connect_when_listening_returns_timeout_error_on_slow_engine() -> None:
    """_connect_when_listening returns asyncio.TimeoutError when the engine takes too long."""
    loop: Final = asyncio.get_running_loop()
    ready: Final[asyncio.Future[str | None]] = loop.create_future()
    # never resolved

    async def connect(address: str) -> None:
        pass  # pragma: no cover

    result = await _connect_when_listening(ready, connect, timedelta(seconds=0.001))
    assert isinstance(result, asyncio.TimeoutError)


def test_engine_http_options_passes_http_config_as_keyword_when_constructor_accepts_it() -> None:
    """Engines that accept http_config (prisma >= 0.13) receive it as http_config=."""

    class EngineWithHttpConfig:
        def __init__(self, http_config: dict) -> None:
            pass

    opts = _engine_http_options(EngineWithHttpConfig, {"timeout": 30})
    assert opts == {"http_config": {"timeout": 30}}


def test_engine_http_options_spreads_config_as_kwargs_for_older_engines() -> None:
    """Engines that do not accept http_config (prisma <= 0.12) receive options spread as kwargs."""

    class OldEngine:
        def __init__(self, timeout: int = 0) -> None:
            pass

    opts = _engine_http_options(OldEngine, {"timeout": 30})
    assert opts == {"timeout": 30}


def test_initialize_query_engine_does_not_import_from_prisma_builder() -> None:
    """initialize_query_engine must not use prisma.builder (removed in prisma 0.13)."""
    import litellm.proxy.db.prisma_engine as engine_module
    import ast
    import inspect

    source = inspect.getsource(engine_module)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module and "prisma.builder" in node.module:
                pytest.fail("prisma_engine.py still imports from prisma.builder, which was removed in prisma 0.13")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "prisma.builder" in alias.name:
                        pytest.fail("prisma_engine.py still imports prisma.builder, which was removed in prisma 0.13")


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", (EngineConnectionError("engine startup failed"), asyncio.CancelledError()))
async def test_failed_engine_startup_clears_connection_state(
    fault: EngineConnectionError | asyncio.CancelledError, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable_engine(_: QueryEngine) -> NoReturn:
        raise fault

    monkeypatch.setattr(QueryEngine, "_ensure_file", unavailable_engine)
    original: Final = Prisma(datasource={"url": "postgresql://unused@localhost/unused"})
    client: Final = PrismaWrapper(original)
    try:
        with pytest.raises(type(fault)) as caught:
            await client.connect()
        assert caught.value is fault
        assert original.is_connected() is False
    finally:
        await client.disconnect()
