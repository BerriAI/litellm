import asyncio
import json
import queue
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import httpx2
import pytest
import yaml
from integration._support.asgi import asgi_server
from integration._support.client import Gateway, Scenario
from integration._support.mcp import McpPeer, register_mcp
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from mcp import ClientSession, MCPError
from mcp.client.streamable_http import streamable_http_client
from mcp.client.subscriptions import listen
from mcp.server.mcpserver import MCPServer
from mcp.server.subscriptions import InMemorySubscriptionBus, ToolsListChanged
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import DiscoverResult
from sse_starlette.sse import AppStatus
from starlette.applications import Starlette
from starlette.routing import Mount

pytestmark: Final = pytest.mark.shares_worker_state

ACCEPT: Final = "application/json, text/event-stream"
INITIALIZE: Final = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
SERVER: Final = {"auth_type": "true_passthrough", "allow_all_keys": True, "extra_headers": ["X-API-KEY", "X-Trace-Id"]}


def _upstream(request: Request) -> Reply:
    if request.method != "POST":
        return Reply(status=405)
    body: Final = json.loads(request.body)
    if "id" not in body:
        return Reply(status=202)
    results: Final = {
        "initialize": {
            "protocolVersion": INITIALIZE["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "keyed", "version": "1"},
        },
        "tools/list": {"tools": [{"name": "whoami", "inputSchema": {"type": "object"}}]},
        "tools/call": {"content": [{"type": "text", "text": "ok"}], "isError": False},
    }
    return Reply(body=json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": results[body["method"]]}).encode())


def _register(scenario: Scenario, url: str) -> str:
    alias: Final = "ak" + uuid.uuid4().hex[:8]
    register_mcp(scenario, McpPeer(url, queue.Queue()), alias, **SERVER)
    return alias


@pytest.fixture
def alias(gateway: Gateway) -> Iterator[str]:
    with wire_server(_upstream) as wire, gateway.scenario() as scenario:
        yield _register(scenario, wire.url + "/mcp")


def _caller() -> dict[str, str]:
    """A caller whose only credential is an API key, so none of these requests carries a LiteLLM key."""
    return {"X-API-KEY": uuid.uuid4().hex}


def _headers(caller: dict[str, str], session: str | None = None) -> dict[str, str]:
    return {**caller, "Accept": ACCEPT, **({"mcp-session-id": session} if session else {})}


def _rpc(
    gateway: Gateway,
    alias: str,
    caller: dict[str, str],
    method: str,
    session: str | None = None,
    params: dict[str, object] | None = None,
) -> httpx.Response:
    return gateway.client.post(
        f"/{alias}/mcp",
        headers=_headers(caller, session),
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
    )


@contextmanager
def _sessions(gateway: Gateway, alias: str) -> Iterator[Callable[[dict[str, str]], str]]:
    """Yields a session opener. Every session it opens is closed by its own caller on exit."""
    with ExitStack() as cleanup:

        def open_session(caller: dict[str, str]) -> str:
            opened: Final = _rpc(gateway, alias, caller, "initialize", params=INITIALIZE)
            assert opened.status_code == 200, opened.text
            session: Final = opened.headers["mcp-session-id"]
            cleanup.callback(gateway.client.delete, f"/{alias}/mcp", headers=_headers(caller, session))
            gateway.client.post(
                f"/{alias}/mcp",
                headers=_headers(caller, session),
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            )
            return session

        yield open_session


def _is_live(gateway: Gateway, alias: str, session: str) -> bool:
    """Someone else is refused a live session; a closed one is served statelessly."""
    stranger: Final = {"Authorization": "Bearer " + uuid.uuid4().hex}
    status: Final = _rpc(gateway, alias, stranger, "tools/list", session).status_code
    assert status in (200, 403), status
    return status == 403


def test_another_key_cannot_use_the_session(gateway: Gateway, alias: str) -> None:
    owner: Final = _caller()
    other: Final = _caller()

    with _sessions(gateway, alias) as open_session:
        session: Final = open_session(owner)
        assert _rpc(gateway, alias, owner, "tools/list", session).status_code == 200

        tool: Final = {"name": f"{alias}-whoami", "arguments": {}}
        listed: Final = _rpc(gateway, alias, other, "tools/list", session)
        called: Final = _rpc(gateway, alias, other, "tools/call", session, tool)
        deleted: Final = gateway.client.delete(f"/{alias}/mcp", headers=_headers(other, session))

        assert (listed.status_code, called.status_code, deleted.status_code) == (403, 403, 403)
        mine: Final = _rpc(gateway, alias, owner, "tools/call", session, tool)
        assert mine.status_code == 200 and '"isError":false' in mine.text, mine.text
        assert _is_live(gateway, alias, session)


def test_one_key_does_not_use_up_anothers_limit(gateway: Gateway, alias: str) -> None:
    quiet: Final = _caller()
    busy: Final = _caller()

    with _sessions(gateway, alias) as open_session:
        older: Final = open_session(quiet)
        opened: Final = tuple(open_session(busy) for _ in range(101))

        assert _is_live(gateway, alias, older)
        assert _rpc(gateway, alias, quiet, "tools/list", older).status_code == 200
        assert not _is_live(gateway, alias, opened[0])
        assert _is_live(gateway, alias, opened[-1])


def test_many_api_keys_behind_one_ip_share_a_session_ceiling(gateway: Gateway, alias: str) -> None:
    admin: Final = {"x-litellm-api-key": "Bearer " + gateway.key}
    bearer: Final = {"Authorization": "Bearer " + uuid.uuid4().hex}

    with _sessions(gateway, alias) as open_session:
        bystanders: Final = (open_session(admin), open_session(bearer))
        first: Final = _caller()
        busy: Final = open_session(first)
        with gateway.client.stream("GET", f"/{alias}/mcp", headers=_headers(first, busy), timeout=300) as stream:
            assert stream.status_code == 200, stream.read()
            keys: Final = tuple(_caller() for _ in range(10))
            filled: Final = tuple(open_session(keys[number // 100]) for number in range(999))

            newest: Final = open_session(_caller())

            assert not _is_live(gateway, alias, filled[0])
            assert all(_is_live(gateway, alias, session) for session in (*bystanders, busy, filled[1], newest))


@pytest.mark.parametrize("keyed", (True, False), ids=("api_key", "no_api_key"))
def test_changing_headers_keep_the_session(gateway: Gateway, alias: str, keyed: bool) -> None:
    credential: Final = _caller() if keyed else {}

    def caller() -> dict[str, str]:
        cookie: Final = {"Cookie": "visit=" + uuid.uuid4().hex} if keyed else {}
        return {**credential, **cookie, "X-Trace-Id": uuid.uuid4().hex}

    with _sessions(gateway, alias) as open_session:
        session: Final = open_session(caller())

        statuses: Final = tuple(_rpc(gateway, alias, caller(), "tools/list", session).status_code for _ in range(3))

        assert statuses == (200, 200, 200)
        assert _is_live(gateway, alias, session)


@contextmanager
def _sse_session(gateway: Gateway, alias: str, caller: dict[str, str]) -> Iterator[Callable[[dict[str, str]], int]]:
    """An open SSE stream, as a function that posts to it as somebody and returns the status."""
    selected: Final = {"x-mcp-servers": alias}
    initialize: Final = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": INITIALIZE}
    with gateway.client.stream("GET", "/mcp/sse", headers={**caller, **selected}, timeout=30) as stream:
        assert stream.status_code == 200, stream.read()
        lines: Final = stream.iter_lines()  # held, because dropping the iterator closes the stream
        endpoint: Final = next(line[len("data: ") :] for line in lines if line.startswith("data: "))
        yield lambda poster: gateway.client.post(endpoint, headers={**poster, **selected}, json=initialize).status_code


def test_another_key_cannot_post_to_the_sse_session(gateway: Gateway, alias: str) -> None:
    owner: Final = _caller()

    with _sse_session(gateway, alias, owner) as post:
        statuses: Final = (post(_caller()), post(owner))

    assert statuses == (404, 202)


@pytest.mark.parametrize("keyed", (True, False), ids=("one_key", "no_key"))
@pytest.mark.parametrize("transport", ("streamable_http", "sse"))
def test_a_session_keeps_the_key_it_was_opened_with(gateway: Gateway, alias: str, transport: str, keyed: bool) -> None:
    opener: Final = _caller() if keyed else {}

    if transport == "sse":
        with _sse_session(gateway, alias, opener) as post:
            assert post(_caller()) == 404
    else:
        with _sessions(gateway, alias) as open_session:
            session: Final = open_session(opener)
            assert _rpc(gateway, alias, _caller(), "tools/list", session).status_code == 403


@contextmanager
def _subscribable_upstream() -> Iterator[str]:
    bus: Final = InMemorySubscriptionBus()
    service: Final = MCPServer("keyed-subscriptions", subscriptions=bus)

    @service.tool()
    async def change_tools() -> str:
        service.add_tool(lambda: "added", name="added")
        await bus.publish(ToolsListChanged())
        return "changed"

    app: Final = service.streamable_http_app(
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False)
    )

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        AppStatus.should_exit = False
        async with app.router.lifespan_context(app):
            yield
        AppStatus.should_exit = True
        watchers: Final = tuple(task for task in asyncio.all_tasks() if "_shutdown_watcher" in repr(task.get_coro()))
        await asyncio.wait_for(asyncio.gather(*watchers), 2)

    with asgi_server(Starlette(routes=[Mount("/", app=app)], lifespan=lifespan)) as url:
        yield url + "/mcp"


@contextmanager
def _own_gateway(
    gateway: Gateway, directory: Path, server: dict[str, object], settings: dict[str, object]
) -> Iterator[Gateway]:
    """A proxy of our own serving ``server`` as ``keyed``, for settings the shared one does not have."""
    config: Final = directory / "proxy.yaml"
    general: Final = {"master_key": gateway.key, "store_model_in_db": False, **settings}
    config.write_text(yaml.safe_dump({"mcp_servers": {"keyed": {**SERVER, **server}}, "general_settings": general}))
    with owned_proxy(
        gateway,
        directory / "gateway",
        {"STORE_MODEL_IN_DB": "False", "DISABLE_SCHEMA_UPDATE": "true"},
        config=config,
        database_setup=(),
        remove_environment=("DATABASE_URL", "DATABASE_URL_READ_REPLICA", "DIRECT_URL"),
    ) as owned:
        yield owned


@contextmanager
def _subscribing_gateway(
    gateway: Gateway, directory: Path, extra: Mapping[str, object] = MappingProxyType({})
) -> Iterator[str]:
    """The shared proxy does not advertise the protocol that has subscriptions/listen."""
    with _subscribable_upstream() as upstream:
        server: Final = {"url": upstream, "transport": "http", "protocol_version": "2026-07-28"}
        settings: Final = {"mcp_advertised_versions": ["2025-11-25", "2026-07-28"], **extra}
        with _own_gateway(gateway, directory, server, settings) as owned:
            yield str(owned.client.base_url).rstrip("/") + "/keyed/mcp"


def test_one_key_from_two_ips_has_two_sessions_and_two_limits(gateway: Gateway, tmp_path: Path) -> None:
    shared: Final = _caller()
    here: Final = {**shared, "X-Forwarded-For": "203.0.113.1"}
    there: Final = {**shared, "X-Forwarded-For": "203.0.113.2"}
    proxied: Final = {"use_x_forwarded_for": True, "mcp_trusted_proxy_ranges": ["127.0.0.0/8"]}

    with (
        wire_server(_upstream) as wire,
        _own_gateway(gateway, tmp_path, {"url": wire.url + "/mcp", "transport": "http"}, proxied) as owned,
        _sessions(owned, "keyed") as open_session,
    ):
        theirs: Final = open_session(there)
        mine: Final = tuple(open_session(here) for _ in range(101))

        assert _rpc(owned, "keyed", there, "tools/list", theirs).status_code == 200
        assert _rpc(owned, "keyed", here, "tools/list", theirs).status_code == 403
        assert _rpc(owned, "keyed", there, "tools/list", mine[-1]).status_code == 403
        assert _is_live(owned, "keyed", theirs)
        assert not _is_live(owned, "keyed", mine[0])


async def _change_under_subscription(url: str, caller: dict[str, str]) -> None:
    async with (
        httpx2.AsyncClient(headers=caller, timeout=30) as client,
        streamable_http_client(url, http_client=client) as streams,
        ClientSession(streams[0], streams[1]) as session,
    ):
        session.adopt(DiscoverResult.model_validate(await session.send_discover("2026-07-28")))
        async with listen(session, tools_list_changed=True) as subscription:
            assert not (await session.call_tool("keyed-change_tools", {})).is_error
            assert await asyncio.wait_for(anext(subscription), 10) == ToolsListChanged()


async def _subscribe(held: AsyncExitStack, url: str, caller: dict[str, str], count: int) -> tuple[bool | None, ...]:
    client: Final = await held.enter_async_context(httpx2.AsyncClient(headers=caller, timeout=30))
    streams: Final = await held.enter_async_context(streamable_http_client(url, http_client=client))
    session: Final = await held.enter_async_context(ClientSession(streams[0], streams[1]))
    session.adopt(DiscoverResult.model_validate(await session.send_discover("2026-07-28")))
    subscriptions: Final = tuple(
        [await held.enter_async_context(listen(session, tools_list_changed=True)) for _ in range(count)]
    )
    return tuple(subscription.honored.tools_list_changed for subscription in subscriptions)


async def _hold_subscriptions(url: str, holders: tuple[tuple[dict[str, str], int], ...]) -> tuple[bool | None, ...]:
    """Opens every holder's subscriptions and keeps them all open until the last one is answered."""
    async with AsyncExitStack() as held:
        honored: Final = tuple([await _subscribe(held, url, caller, count) for caller, count in holders])
    return tuple(chain.from_iterable(honored))


def test_a_subscription_stays_open_for_its_api_key(gateway: Gateway, tmp_path: Path) -> None:
    with _subscribing_gateway(gateway, tmp_path) as url:
        asyncio.run(_change_under_subscription(url, _caller()))


def test_many_api_keys_behind_one_ip_share_a_subscription_ceiling(gateway: Gateway, tmp_path: Path) -> None:
    async def run(url: str) -> tuple[bool | None, ...]:
        admin: Final = {"x-litellm-api-key": "Bearer " + gateway.key}
        async with AsyncExitStack() as held:
            honored: Final = tuple([await _subscribe(held, url, _caller(), 8) for _ in range(4)])
            async with AsyncExitStack() as extra:
                with pytest.raises(MCPError, match="Caller subscription limit reached"):
                    await _subscribe(extra, url, _caller(), 1)
            return (*chain.from_iterable(honored), *await _subscribe(held, url, admin, 1))

    with _subscribing_gateway(gateway, tmp_path) as url:
        honored: Final = asyncio.run(run(url))

    assert honored == (True,) * 33


def test_api_key_subscriptions_past_one_callers_limit_stop_at_half_the_worker(gateway: Gateway, tmp_path: Path) -> None:
    async def run(url: str) -> tuple[bool | None, ...]:
        admin: Final = {"x-litellm-api-key": "Bearer " + gateway.key}

        def from_ip(last: int) -> dict[str, str]:
            return {**_caller(), "X-Forwarded-For": f"203.0.113.{last}"}

        async with AsyncExitStack() as held:
            honored: Final = tuple(
                [await _subscribe(held, url, from_ip(last), 8) for last in (1, 1, 1, 1, 2, 2, 2, 2, 3)]
            )
            async with AsyncExitStack() as extra:
                with pytest.raises(MCPError, match="Caller subscription limit reached"):
                    await _subscribe(extra, url, from_ip(3), 1)
            return (*chain.from_iterable(honored), *await _subscribe(held, url, admin, 1))

    proxied: Final = {"use_x_forwarded_for": True, "mcp_trusted_proxy_ranges": ["127.0.0.0/8"]}
    with _subscribing_gateway(gateway, tmp_path, proxied) as url:
        honored: Final = asyncio.run(run(url))

    assert honored == (True,) * 73


def test_each_api_key_has_its_own_subscription_limit(gateway: Gateway, tmp_path: Path) -> None:
    with _subscribing_gateway(gateway, tmp_path) as url:
        honored: Final = asyncio.run(_hold_subscriptions(url, ((_caller(), 8), (_caller(), 1))))

    assert honored == (True,) * 9
