import asyncio
import secrets
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, Mock, PropertyMock

import httpx2
import pytest
from fastapi import HTTPException
from mcp import ClientSession, MCPError
from mcp.server.context import ServerRequestContext
from mcp.server.session import ServerSession
from mcp.server.subscriptions import ListenHandler
from mcp.shared.subscriptions import SUBSCRIPTION_ID_META_KEY, PromptsListChanged, ToolsListChanged
from mcp.types import (
    INVALID_REQUEST,
    REQUEST_TIMEOUT,
    ListToolsRequest,
    ListToolsResult,
    ServerCapabilities,
    SubscriptionFilter,
    SubscriptionsListenRequestParams,
    ToolsCapability,
)

from litellm.mcp_client.client import MCPClient
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.mcp_server import subscriptions
from litellm.proxy.mcp_server.contracts import OperationContext
from litellm.proxy.mcp_server.operations import prepare_context
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests._support.mcp_auth_profiles import (
    ProfileUpstream,
    caller_granted,
    install_profile_manager,
    profile_manager,
    tickets_server,
)


def allow_one_request(monkeypatch: pytest.MonkeyPatch, user_id: str, *server_ids: str) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

    windows: Final = {(user_id, server_id): asyncio.Semaphore(1) for server_id in server_ids}

    async def enforce(user: UserAPIKeyAuth | None, server: MCPServer) -> None:
        window: Final = windows[(user.user_id if user is not None else None, server.server_id)]
        if window.locked():
            raise ProxyRateLimitError(detail=f"{server.server_id} RPM exceeded")
        await window.acquire()

    monkeypatch.setattr(proxy_server, "proxy_logging_obj", SimpleNamespace(enforce_mcp_server_rate_limits=enforce))


def context(session: ServerSession, revision: str = "2026-07-28") -> ServerRequestContext:
    return ServerRequestContext(
        session=session,
        lifespan_context=None,
        protocol_version=revision,
        method="subscriptions/listen",
        request_id="listener",
    )


class _ListingGateway:
    def __init__(self, *, result: ListToolsResult | None = None, error: MCPError | None = None) -> None:
        self._result: ListToolsResult | None = result
        self._error: MCPError | None = error

    async def execute(self, _operation: ListToolsRequest, _context: OperationContext) -> ListToolsResult:
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


@pytest.mark.asyncio
async def test_queued_notification_rechecks_authority_before_delivery() -> None:
    bus: Final = subscriptions._ListenerBus()
    sender: Final = Mock(spec=ServerSession)
    first_delivery: Final = asyncio.Event()
    release: Final = asyncio.Event()
    revoked: Final = asyncio.Event()
    observed: Final[list[str]] = []

    async def send(notification, related_request_id=None) -> None:
        assert related_request_id == "listener"
        observed.append(notification.method)
        if notification.method == "notifications/tools/list_changed":
            first_delivery.set()
            await release.wait()

    async def authorize() -> OperationContext:
        if revoked.is_set():
            raise HTTPException(status_code=403, detail="Revoked caller")
        return OperationContext(_caller=UserAPIKeyAuth(user_id="alice"))

    sender.send_notification = AsyncMock(side_effect=send)
    handler: Final = ListenHandler(bus, max_buffered_events=2)
    request: Final = SubscriptionsListenRequestParams(
        notifications=SubscriptionFilter(tools_list_changed=True, prompts_list_changed=True)
    )
    task: Final = asyncio.create_task(handler(context(subscriptions._AuthorizedSession(sender, authorize)), request))
    try:
        await asyncio.wait_for(bus.ready.wait(), 1)
        await bus.publish(ToolsListChanged())
        await asyncio.wait_for(first_delivery.wait(), 1)
        await bus.publish(PromptsListChanged())
        revoked.set()
        release.set()
        with pytest.raises(HTTPException, match="Revoked caller"):
            await asyncio.wait_for(task, 1)
        assert observed == ["notifications/subscriptions/acknowledged", "notifications/tools/list_changed"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", ["2024-11-05", "2025-11-25"])
async def test_legacy_listener_rejected_before_upstream_work(revision: str) -> None:
    authorize: Final = AsyncMock()
    service: Final = subscriptions.GatewaySubscriptions()
    with pytest.raises(MCPError, match="modern MCP protocol"):
        await service.listen(
            context(Mock(spec=ServerSession), revision),
            SubscriptionsListenRequestParams(notifications=SubscriptionFilter(tools_list_changed=True)),
            authorize,
            "alice",
        )
    authorize.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["stdio", "multiple-resources", "denied"])
async def test_unsupported_targets_do_not_open_upstream_listeners(mode: str) -> None:
    client: Final = MCPClient(server_url="http://127.0.0.1:1/mcp", transport_type=MCPTransport.http)
    server: Final = MCPServer(
        server_id="upstream",
        name="upstream",
        url="http://localhost/mcp",
        transport="stdio" if mode == "stdio" else "http",
        protocol_version="2025-11-25" if mode == "legacy" else "2026-07-28",
    )
    target: Final = subscriptions.SubscriptionTarget(server, client, "synthetic-fingerprint")
    targets: Final = () if mode == "denied" else (target, target) if mode == "multiple-resources" else (target,)

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return targets

    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve)
    request: Final = SubscriptionsListenRequestParams(
        notifications=SubscriptionFilter(resource_subscriptions=["test://value"])
    )
    error: Final = HTTPException if mode == "denied" else MCPError
    expected: Final = {
        "stdio": "Modern upstream subscriptions require HTTP",
        "multiple-resources": "exactly one allowed server",
        "denied": "No authorized MCP subscription targets",
    }[mode]
    with pytest.raises(error, match=expected):
        await service.listen(
            context(Mock(spec=ServerSession)), request, AsyncMock(return_value=OperationContext(_caller=None)), "alice"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("second_owner", ["alice", "bob"])
async def test_listener_limits_release_capacity_after_cancellation(second_owner: str) -> None:
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def prepare(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        entered.set()
        await release.wait()
        return ()

    prepare_mock: Final = AsyncMock(side_effect=prepare)
    service: Final = subscriptions.GatewaySubscriptions(max_listeners=1, max_per_caller=1, resolve_targets=prepare_mock)
    request: Final = SubscriptionsListenRequestParams(notifications=SubscriptionFilter(tools_list_changed=True))
    authorize: Final = AsyncMock(return_value=OperationContext(_caller=None))
    ctx: Final = context(Mock(spec=ServerSession))
    first: Final = asyncio.create_task(service.listen(ctx, request, authorize, "alice"))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        with pytest.raises(MCPError, match=r"[Ss]ubscription limit reached"):
            await service.listen(ctx, request, authorize, second_owner)
        assert prepare_mock.await_count == 1
    finally:
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
    release.set()
    with pytest.raises(HTTPException, match="No authorized MCP subscription targets"):
        await service.listen(ctx, request, authorize, second_owner)
    assert prepare_mock.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_signal", ["SIGTERM", "SIGINT"])
async def test_subscription_closes_with_its_result_when_the_proxy_gets_an_exit_signal(
    monkeypatch: pytest.MonkeyPatch, exit_signal: str
) -> None:
    import signal
    from contextlib import asynccontextmanager

    from uvicorn import Config
    from uvicorn import Server as UvicornServer

    from litellm.proxy.mcp_server import server
    from litellm.proxy.shutdown.graceful_shutdown_manager import GracefulShutdownManager

    listening: Final = asyncio.Event()

    async def listen(*_args: object) -> None:
        listening.set()
        await asyncio.Event().wait()

    @asynccontextmanager
    async def authorized(_ctx: ServerRequestContext):
        yield SimpleNamespace(owner="alice")

    monkeypatch.setattr(server.subscriptions, "listen", listen)
    monkeypatch.setattr(server, "_subscription_authorization", authorized)
    uvicorn_server: Final = UvicornServer(Config("unused:app"))
    original_sigterm: Final = signal.signal(signal.SIGTERM, uvicorn_server.handle_exit)
    original_sigint: Final = signal.signal(signal.SIGINT, uvicorn_server.handle_exit)
    GracefulShutdownManager.reset()
    try:
        with GracefulShutdownManager.drain_sse_responses_on_exit_signal():
            subscription: Final = asyncio.create_task(
                server.listen_subscriptions(
                    context(Mock(spec=ServerSession)),
                    SubscriptionsListenRequestParams(notifications=SubscriptionFilter(tools_list_changed=True)),
                )
            )
            await asyncio.wait_for(listening.wait(), timeout=5)
            signal.raise_signal(getattr(signal, exit_signal))
            result: Final = await asyncio.wait_for(subscription, timeout=5)
    finally:
        signal.signal(signal.SIGTERM, original_sigterm)
        signal.signal(signal.SIGINT, original_sigint)
        GracefulShutdownManager.reset()

    assert result.meta == {SUBSCRIPTION_ID_META_KEY: "listener"}


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy_mode", [False, True])
async def test_subscription_requires_a_supported_http_gateway_route(proxy_mode: bool) -> None:
    from litellm.proxy.mcp_server import server

    token = server._mcp_proxy_mode.set(proxy_mode)
    try:
        error = MCPError if proxy_mode else HTTPException
        with pytest.raises(error) as rejected:
            await server.listen_subscriptions(
                context(Mock(spec=ServerSession)),
                SubscriptionsListenRequestParams(notifications=SubscriptionFilter(tools_list_changed=True)),
            )
        if proxy_mode:
            assert rejected.value.code == -32601
            assert "/mcp/proxy" in str(rejected.value)
        else:
            assert rejected.value.status_code == 400
            assert "HTTP request" in rejected.value.detail
    finally:
        server._mcp_proxy_mode.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [None, "user_id", "team_id", "org_id", "end_user_id", "api_key"])
async def test_subscription_authorization_preserves_original_caller(changed: str | None) -> None:
    from dataclasses import replace

    from litellm.proxy.mcp_server.server import _owner_fingerprint_for

    initial = OperationContext(_caller=UserAPIKeyAuth(api_key="first", user_id="alice", team_id="team"))
    current = replace(
        initial,
        _caller=initial.user_api_key_auth.model_copy(update={changed: "different"})
        if changed
        else initial.user_api_key_auth,
    )

    async def refresh() -> OperationContext:
        return current

    authorization = subscriptions.SubscriptionAuthorization(initial, refresh, _owner_fingerprint_for)
    if changed:
        with pytest.raises(HTTPException, match="Subscription caller changed"):
            await authorization()
    else:
        assert await authorization() is current
        assert authorization.owner == _owner_fingerprint_for(initial.user_api_key_auth)


@pytest.mark.asyncio
async def test_legacy_events_filter_resource_updates_and_unsubscribe_on_exit() -> None:
    from mcp.shared.subscriptions import ResourceUpdated
    from mcp.types import (
        ResourcesCapability,
        ResourceUpdatedNotification,
        ResourceUpdatedNotificationParams,
        ServerCapabilities,
        ToolListChangedNotification,
        ToolsCapability,
    )

    session = Mock()
    session.server_capabilities = ServerCapabilities(
        tools=ToolsCapability(list_changed=True), resources=ResourcesCapability(subscribe=True)
    )
    session.send_request = AsyncMock()
    events = subscriptions.LegacyNotifications()
    requested = SubscriptionFilter(
        tools_list_changed=True, prompts_list_changed=True, resource_subscriptions=["test://value"]
    )
    async with events.listen(session, requested) as listener:
        assert listener.honored == SubscriptionFilter(tools_list_changed=True, resource_subscriptions=["test://value"])
        await events.receive(ResourceUpdatedNotification(params=ResourceUpdatedNotificationParams(uri="test://other")))
        await events.receive(ToolListChangedNotification())
        await events.receive(ResourceUpdatedNotification(params=ResourceUpdatedNotificationParams(uri="test://value")))
        assert await anext(listener) == ToolsListChanged()
        assert await anext(listener) == ResourceUpdated(uri="test://value")
    assert [(call.args[0].method, str(call.args[0].params.uri)) for call in session.send_request.await_args_list] == [
        ("resources/subscribe", "test://value"),
        ("resources/unsubscribe", "test://value"),
    ]


@pytest.mark.asyncio
async def test_legacy_notification_overflow_closes_instead_of_silently_losing_changes() -> None:
    from mcp.types import ServerCapabilities, ToolListChangedNotification, ToolsCapability

    session = Mock()
    session.server_capabilities = ServerCapabilities(tools=ToolsCapability(list_changed=True))
    events = subscriptions.LegacyNotifications(max_buffered_events=1)
    async with events.listen(session, SubscriptionFilter(tools_list_changed=True)) as listener:
        await events.receive(ToolListChangedNotification())
        await events.receive(ToolListChangedNotification())
        with pytest.raises(MCPError, match="overflow"):
            await anext(listener)


@pytest.mark.asyncio
async def test_partial_legacy_resource_setup_only_unsubscribes_accepted_resources() -> None:
    from mcp.types import ResourcesCapability, ServerCapabilities

    session = Mock()
    session.server_capabilities = ServerCapabilities(resources=ResourcesCapability(subscribe=True))
    session.send_request = AsyncMock(side_effect=[None, MCPError(code=-32602, message="Denied resource"), None, None])
    events = subscriptions.LegacyNotifications()
    with pytest.raises(MCPError, match="Denied resource"):
        async with events.listen(
            session, SubscriptionFilter(resource_subscriptions=["test://allowed", "test://denied"])
        ):
            pytest.fail("Rejected setup must not acknowledge a listener")
    assert [(call.args[0].method, str(call.args[0].params.uri)) for call in session.send_request.await_args_list] == [
        ("resources/subscribe", "test://allowed"),
        ("resources/subscribe", "test://denied"),
        ("resources/unsubscribe", "test://allowed"),
    ]


@pytest.mark.parametrize("code", [INVALID_REQUEST, REQUEST_TIMEOUT])
@pytest.mark.asyncio
async def test_idle_legacy_listener_reports_a_forgotten_upstream_session_as_lost(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    import anyio

    session: Final = Mock()
    session.server_capabilities = None
    session.send_ping = AsyncMock(side_effect=MCPError(code=code, message="Ping failed"))
    deadline: Final = anyio.move_on_after
    monkeypatch.setattr(subscriptions.anyio, "move_on_after", lambda seconds, **kw: deadline(0.001, **kw))
    events: Final = subscriptions.LegacyNotifications()
    with pytest.raises(subscriptions.UpstreamSessionLost, match="Ping failed"):
        async with events.listen(session, SubscriptionFilter()) as listener:
            await anext(listener)


@pytest.mark.asyncio
async def test_idle_legacy_listener_keeps_its_own_ping_timeout_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    import anyio

    async def time_out() -> None:
        try:
            raise TimeoutError
        except TimeoutError:
            raise MCPError(code=REQUEST_TIMEOUT, message="Ping timed out")  # noqa: B904  # the SDK raises its timeout with an implicit TimeoutError context

    session: Final = Mock()
    session.server_capabilities = None
    session.send_ping = time_out
    deadline: Final = anyio.move_on_after
    monkeypatch.setattr(subscriptions.anyio, "move_on_after", lambda seconds, **kw: deadline(0.001, **kw))
    events: Final = subscriptions.LegacyNotifications()
    with pytest.raises(MCPError, match="Ping timed out") as raised:
        async with events.listen(session, SubscriptionFilter()) as listener:
            await anext(listener)
    assert not subscriptions._upstream_is_lost(raised.value, session_opened=True)


@pytest.mark.asyncio
async def test_legacy_initialization_waiters_are_session_local_and_released_on_failure() -> None:
    import anyio

    service = subscriptions.GatewaySubscriptions()
    first = context(Mock(spec=ServerSession), "2025-11-25")
    second = context(Mock(spec=ServerSession), "2025-11-25")
    async with service.initializing(first) as started:
        assert started
        async with service.initializing(first) as duplicate:
            assert not duplicate
        waiter = asyncio.create_task(service.wait_initialized(first))
        await anyio.lowlevel.checkpoint()
        assert not waiter.done()
        await service.wait_initialized(second)
        assert not waiter.done()
    await waiter
    async with service.initializing(first) as restarted:
        assert restarted


@pytest.mark.asyncio
async def test_legacy_list_stops_waiting_for_initialization_at_the_listing_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initialization_began: Final = asyncio.get_running_loop().time() - subscriptions.MCP_TOOL_LISTING_TIMEOUT
    monkeypatch.setattr(subscriptions.anyio, "current_time", lambda: initialization_began)
    service: Final = subscriptions.GatewaySubscriptions()
    session: Final = context(Mock(spec=ServerSession), "2025-11-25")
    async with service.initializing(session) as started:
        assert started
        await asyncio.wait_for(service.wait_initialized(session), timeout=5)


@pytest.mark.asyncio
async def test_sessionless_legacy_resource_subscription_is_rejected() -> None:
    session = Mock(spec=ServerSession)
    session.client_params = None
    service = subscriptions.GatewaySubscriptions()
    with pytest.raises(MCPError, match="live legacy session"):
        await service.legacy_resource(context(session, "2025-11-25"), "test://value", subscribe=True)


@pytest.mark.asyncio
async def test_legacy_upstream_without_capabilities_does_not_receive_subscribe() -> None:
    session = Mock()
    session.server_capabilities = None
    session.send_request = AsyncMock()
    events = subscriptions.LegacyNotifications()
    async with events.listen(
        session, SubscriptionFilter(tools_list_changed=True, resource_subscriptions=["test://value"])
    ) as listener:
        assert listener.honored == SubscriptionFilter()
    session.send_request.assert_not_awaited()


@pytest.mark.parametrize("proxy_mode", [False, True])
def test_legacy_notification_capabilities_require_a_notification_route(proxy_mode: bool) -> None:
    from litellm.proxy.mcp_server import server

    token = server._mcp_proxy_mode.set(proxy_mode)
    try:
        capabilities = server.server.create_initialization_options().capabilities
        assert capabilities.tools.list_changed is (not proxy_mode)
        if proxy_mode:
            assert capabilities.resources is None
    finally:
        server._mcp_proxy_mode.reset(token)


@pytest.mark.asyncio
async def test_idle_legacy_listener_detects_closed_upstream_without_restarting_work(monkeypatch) -> None:
    import anyio

    session = Mock()
    session.server_capabilities = None
    session.send_ping = AsyncMock(side_effect=OSError("Upstream closed"))
    deadline = anyio.move_on_after
    monkeypatch.setattr(subscriptions.anyio, "move_on_after", lambda seconds, **kw: deadline(0.001, **kw))
    events = subscriptions.LegacyNotifications()
    with pytest.raises(OSError, match="Upstream closed"):
        async with events.listen(session, SubscriptionFilter()) as listener:
            await anext(listener)
    session.send_ping.assert_awaited_once()
    session.send_request.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["subscribe_resource", "unsubscribe_resource"])
async def test_proxy_route_rejects_legacy_resource_subscription_before_setup(method: str) -> None:
    from mcp.types import SubscribeRequestParams, UnsubscribeRequestParams

    from litellm.proxy.mcp_server import server

    params = (SubscribeRequestParams if method == "subscribe_resource" else UnsubscribeRequestParams)(
        uri="test://value"
    )
    token = server._mcp_proxy_mode.set(True)
    try:
        with pytest.raises(MCPError, match="/mcp/proxy"):
            await getattr(server, method)(context(Mock(spec=ServerSession)), params)
    finally:
        server._mcp_proxy_mode.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_requests", "tools_list_admitted"),
    [((), True), (("subscriptions/listen",), False), (("resources/subscribe",), False)],
)
async def test_only_client_initiated_listeners_consume_server_rate_limit(
    monkeypatch: pytest.MonkeyPatch, client_requests: tuple[str, ...], tools_list_admitted: bool
) -> None:
    from litellm.proxy.mcp_server import operations

    allow_one_request(monkeypatch, "alice", "upstream")
    opened: Final = asyncio.Queue[None]()

    async def hold_upstream(*_: object, **__: object) -> None:
        opened.put_nowait(None)
        await asyncio.Event().wait()

    client: Final = Mock(spec=MCPClient)
    client.run_with_session = AsyncMock(side_effect=hold_upstream)
    server: Final = MCPServer(server_id="upstream", name="upstream", url="http://localhost/mcp", transport="http")
    target: Final = subscriptions.SubscriptionTarget(server, client, "synthetic-fingerprint")

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return (target,)

    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve)
    caller: Final = OperationContext(_caller=UserAPIKeyAuth(user_id="alice"))
    authorize: Final = AsyncMock(return_value=caller)
    session: Final = Mock(spec=ServerSession)
    session.client_params = Mock()
    legacy: Final = context(session, "2025-11-25")
    requests: Final = {
        "subscriptions/listen": lambda: service.listen(
            context(Mock(spec=ServerSession)),
            SubscriptionsListenRequestParams(notifications=SubscriptionFilter(tools_list_changed=True)),
            authorize,
            "alice",
        ),
        "resources/subscribe": lambda: service.legacy_resource(legacy, "test://value", subscribe=True),
    }
    authorization: Final = subscriptions.SubscriptionAuthorization(caller, authorize, lambda *_: "alice")
    starts: Final = (lambda: service.legacy_session(legacy, authorization), *(requests[r] for r in client_requests))
    tasks: Final = tuple(asyncio.create_task(start()) for start in starts)
    try:
        for _ in tasks:
            await asyncio.wait_for(opened.get(), 1)
        rejection: Final = await operations._mcp_server_rate_limit_rejection(server, caller.user_api_key_auth)
        assert (rejection is None) is tools_list_admitted
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_legacy_listener_catalog_refreshes_do_not_consume_server_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.types import ListToolsResult, ServerCapabilities, Tool, ToolsCapability

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import catalog, operations
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerListOk

    server: Final = MCPServer(server_id="list-changed", name="list-changed", transport=MCPTransport.http)
    caller: Final = UserAPIKeyAuth(api_key="list-changed-key", user_id="alice")
    allow_one_request(monkeypatch, "alice", "list-changed")
    listed: Final = asyncio.Queue[None]()

    async def fetch_tools(_: MCPServer, **__: object) -> tuple[ListToolsResult, ServerListOk]:
        listed.put_nowait(None)
        return ListToolsResult(tools=[Tool(name="add", inputSchema={"type": "object"})]), ServerListOk(tool_count=1)

    monkeypatch.setenv("LITELLM_SALT_KEY", "list-changed-test-key")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(operations.global_mcp_server_manager, "registry", {server.server_id: server})
    monkeypatch.setattr(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr(catalog, "get_filtered_server_tools", fetch_tools)

    upstream: Final = Mock()
    upstream.server_capabilities = ServerCapabilities(tools=ToolsCapability(list_changed=True))
    upstream.protocol_version = "2025-11-25"
    upstream.send_ping = AsyncMock()

    async def run_with_session(connected, **_: object) -> None:
        await connected(upstream)

    client: Final = Mock(spec=MCPClient)
    client.run_with_session = AsyncMock(side_effect=run_with_session)
    target: Final = subscriptions.SubscriptionTarget(server, client, "synthetic-fingerprint")

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return (target,)

    initial: Final = operations.prepare_context(user_api_key_auth=caller, mcp_servers=[server.server_id])
    authorize: Final = AsyncMock(return_value=initial)
    session: Final = Mock(spec=ServerSession)
    session.client_params = Mock()
    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve)
    listener: Final = asyncio.create_task(
        service.legacy_session(
            context(session, "2025-11-25"),
            subscriptions.SubscriptionAuthorization(initial, authorize, lambda *_: "alice"),
        )
    )
    try:
        for _ in range(2):
            await asyncio.wait_for(listed.get(), 5)
        assert await operations._mcp_server_rate_limit_rejection(server, caller) is None
    finally:
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)


@pytest.mark.asyncio
async def test_all_failed_tools_listing_keeps_empty_catalog_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server.catalog import ToolListingFailedOutright

    listener_context: Final = OperationContext(_caller=UserAPIKeyAuth(user_id="listener"))
    empty_gateway: Final = _ListingGateway(result=ListToolsResult(tools=[]))
    monkeypatch.setattr("litellm.proxy.mcp_server.operations.GatewayOperations", lambda: empty_gateway)
    empty_digest: Final = await subscriptions._listing(ToolsListChanged(), listener_context)

    failed_gateway: Final = _ListingGateway(
        error=ToolListingFailedOutright(code=-32603, message="Every MCP server in scope failed")
    )
    monkeypatch.setattr("litellm.proxy.mcp_server.operations.GatewayOperations", lambda: failed_gateway)
    failed_digest: Final = await subscriptions._listing(ToolsListChanged(), listener_context)

    assert failed_digest == empty_digest


@pytest.mark.asyncio
async def test_tools_listing_propagates_other_mcp_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    failure: Final = MCPError(code=-32602, message="Bad cursor")
    gateway: Final = _ListingGateway(error=failure)
    monkeypatch.setattr("litellm.proxy.mcp_server.operations.GatewayOperations", lambda: gateway)
    listener_context: Final = OperationContext(_caller=UserAPIKeyAuth(user_id="listener"))

    expected_error: Final = pytest.raises(MCPError)
    with expected_error as exc_info:
        await subscriptions._listing(ToolsListChanged(), listener_context)

    assert exc_info.value is failure


@pytest.mark.asyncio
@pytest.mark.parametrize("granted", [None, "bots"])
async def test_a_subscription_target_connects_with_the_callers_selected_credential(
    monkeypatch: pytest.MonkeyPatch, granted: str | None
) -> None:
    install_profile_manager(monkeypatch, profile_manager(tickets_server(), ProfileUpstream()))
    reference: Final = await subscriptions._targets(prepare_context(caller_granted(None)))
    selected: Final = await subscriptions._targets(prepare_context(caller_granted(granted)))

    assert (selected[0].credential == reference[0].credential) == (granted is None)


@pytest.mark.asyncio
async def test_an_unusable_profile_on_one_of_two_servers_refuses_subscription_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = ProfileUpstream()
    manager: Final = profile_manager(tickets_server(), upstream)
    wiki: Final = tickets_server(
        profiles=(),
        overrides={"server_id": "wiki", "name": "wiki", "alias": "wiki", "url": "https://wiki.example.com/mcp"},
    )
    manager.config_mcp_servers = {**manager.config_mcp_servers, "wiki": wiki}
    install_profile_manager(monkeypatch, manager)

    with pytest.raises(HTTPException) as refused:
        await subscriptions._targets(prepare_context(caller_granted("ghost")))

    assert refused.value.status_code == 500


@pytest.mark.asyncio
async def test_upstream_targets_started_concurrently(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Awaitable, Callable

    from mcp import ClientSession
    from mcp.types import ServerCapabilities, ToolsCapability

    from litellm.proxy.mcp_server import operations

    caller: Final = UserAPIKeyAuth(user_id="alice")
    servers: Final = tuple(
        MCPServer(
            server_id=f"target-{i}",
            name=f"target-{i}",
            url=f"http://localhost/{i}",
            transport="http",
            protocol_version="2026-07-28",
        )
        for i in range(3)
    )
    empty_gateway: Final = _ListingGateway(result=ListToolsResult(tools=[]))
    monkeypatch.setattr("litellm.proxy.mcp_server.operations.GatewayOperations", lambda: empty_gateway)

    started: Final = asyncio.Queue[int]()
    release: Final = asyncio.Event()

    def make_client(idx: int) -> Mock:
        upstream: Final = Mock(spec=ClientSession)
        upstream.server_capabilities = ServerCapabilities(tools=ToolsCapability(list_changed=True))
        upstream.protocol_version = "2025-11-25"
        upstream.send_ping = AsyncMock()

        async def run_with_session(
            connected: Callable[[ClientSession], Awaitable[None]],
            on_notification: object = None,
        ) -> None:
            _ = on_notification
            started.put_nowait(idx)
            await release.wait()
            await connected(upstream)

        client: Final = Mock(spec=MCPClient)
        client.run_with_session = AsyncMock(side_effect=run_with_session)
        return client

    targets: Final = tuple(
        subscriptions.SubscriptionTarget(s, make_client(i), f"fingerprint-{i}") for i, s in enumerate(servers)
    )

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return targets

    initial: Final = operations.prepare_context(user_api_key_auth=caller, mcp_servers=[s.server_id for s in servers])
    authorize: Final = AsyncMock(return_value=initial)
    session: Final = Mock(spec=ServerSession)
    session.client_params = Mock()
    session.send_notification = AsyncMock()

    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve)
    key: Final = id(session.client_params)
    ready: Final = asyncio.Event()
    service._initializing = {key: ready}

    listener: Final = asyncio.create_task(
        service.legacy_session(
            context(session, "2025-11-25"),
            subscriptions.SubscriptionAuthorization(initial, authorize, lambda *_: "alice"),
        )
    )
    try:
        started_targets: Final = frozenset([await asyncio.wait_for(started.get(), timeout=5.0) for _ in servers])
        assert started_targets == frozenset(range(len(servers)))
        release.set()
        await asyncio.wait_for(ready.wait(), timeout=5.0)
        assert ready.is_set()
    finally:
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)


@pytest.mark.asyncio
async def test_upstream_target_startup_failure_closes_peers_after_their_handshake_and_releases_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Awaitable, Callable

    from mcp import ClientSession
    from mcp.types import ServerCapabilities, ToolsCapability

    from litellm.proxy.mcp_server import operations

    caller: Final = UserAPIKeyAuth(user_id="alice")
    servers: Final = tuple(
        MCPServer(
            server_id=f"fail-target-{i}",
            name=f"fail-target-{i}",
            url=f"http://localhost/{i}",
            transport="http",
            protocol_version="2026-07-28",
        )
        for i in range(3)
    )
    empty_gateway: Final = _ListingGateway(result=ListToolsResult(tools=[]))
    monkeypatch.setattr("litellm.proxy.mcp_server.operations.GatewayOperations", lambda: empty_gateway)

    handshakes: Final = asyncio.Queue[int]()
    closed_sessions: Final = asyncio.Queue[int]()
    peer_connecting: Final = asyncio.Event()
    rejecting: Final = Mock(spec=ClientSession)
    type(rejecting).server_capabilities = PropertyMock(
        side_effect=MCPError(code=-32000, message="upstream rejected the subscription")
    )

    def make_client(idx: int) -> Mock:
        upstream: Final = Mock(spec=ClientSession)
        upstream.server_capabilities = ServerCapabilities(tools=ToolsCapability(list_changed=True))
        upstream.protocol_version = "2025-11-25"
        upstream.send_ping = AsyncMock()

        async def run_with_session(
            connected: Callable[[ClientSession], Awaitable[None]],
            on_notification: object = None,
        ) -> None:
            _ = on_notification
            if idx == 1:
                await peer_connecting.wait()
                await connected(rejecting)
                return
            peer_connecting.set()
            await asyncio.sleep(0.05)
            handshakes.put_nowait(idx)
            try:
                await connected(upstream)
            finally:
                closed_sessions.put_nowait(idx)

        client: Final = Mock(spec=MCPClient)
        client.run_with_session = AsyncMock(side_effect=run_with_session)
        return client

    targets: Final = tuple(
        subscriptions.SubscriptionTarget(s, make_client(i), f"fingerprint-{i}") for i, s in enumerate(servers)
    )

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return targets

    initial: Final = operations.prepare_context(user_api_key_auth=caller, mcp_servers=[s.server_id for s in servers])
    authorize: Final = AsyncMock(return_value=initial)
    session: Final = Mock(spec=ServerSession)
    session.client_params = Mock()
    session.send_notification = AsyncMock()

    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve)
    initial_upstream_borrowed: Final = service._upstream_slots.borrowed_tokens
    initial_listener_borrowed: Final = service._slots.borrowed_tokens

    expected_error: Final = pytest.raises(MCPError)
    with expected_error as exc_info:
        await service.legacy_session(
            context(session, "2025-11-25"),
            subscriptions.SubscriptionAuthorization(initial, authorize, lambda *_: "alice"),
        )

    assert exc_info.value.error.code == -32000
    assert "upstream rejected the subscription" in exc_info.value.error.message
    assert frozenset(handshakes.get_nowait() for _ in range(handshakes.qsize())) == {0, 2}
    assert frozenset(closed_sessions.get_nowait() for _ in range(closed_sessions.qsize())) == {0, 2}
    assert service._upstream_slots.borrowed_tokens == initial_upstream_borrowed
    assert service._slots.borrowed_tokens == initial_listener_borrowed


@pytest.mark.asyncio
async def test_legacy_upstream_connect_failure_keeps_the_upstream_address_out_of_the_client_error() -> None:
    server: Final = MCPServer(server_id="internal", name="internal", url="http://10.0.0.5:8443/mcp", transport="http")
    client: Final = Mock(spec=MCPClient)
    client.run_with_session = AsyncMock(side_effect=OSError("connect to 10.0.0.5:8443 failed"))

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return (subscriptions.SubscriptionTarget(server, client, "fingerprint"),)

    initial: Final = prepare_context(user_api_key_auth=UserAPIKeyAuth(user_id="alice"), mcp_servers=["internal"])
    session: Final = Mock(spec=ServerSession)
    session.client_params = Mock()
    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve)

    (outcome,) = await asyncio.gather(
        service.legacy_session(
            context(session, "2025-11-25"),
            subscriptions.SubscriptionAuthorization(initial, AsyncMock(return_value=initial), lambda *_: "alice"),
        ),
        return_exceptions=True,
    )
    assert isinstance(outcome, Exception)
    assert "10.0.0.5" not in str(outcome)


@pytest.mark.asyncio
async def test_legacy_listener_refused_when_its_server_changes_during_relay_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp import ClientSession
    from mcp.types import ServerCapabilities

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import operations

    manager: Final = operations.global_mcp_server_manager
    original: Final = MCPServer(server_id="watched", name="watched", url="http://localhost/v1", transport="http")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(manager, "registry", {original.server_id: original})
    upstream: Final = Mock(spec=ClientSession)
    upstream.server_capabilities = ServerCapabilities()

    async def edit_during_setup(connected, on_notification=None) -> None:
        _ = on_notification
        edited: Final = original.model_copy(update={"url": "http://localhost/v2"})
        monkeypatch.setattr(manager, "registry", {original.server_id: edited})
        await connected(upstream)

    client: Final = Mock(spec=MCPClient)
    client.run_with_session = AsyncMock(side_effect=edit_during_setup)

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        async with manager.catalog.operation() as snapshot:
            return (subscriptions.SubscriptionTarget(snapshot.servers[original.server_id], client, "fingerprint"),)

    initial: Final = prepare_context(user_api_key_auth=UserAPIKeyAuth(user_id="alice"), mcp_servers=["watched"])
    session: Final = Mock(spec=ServerSession)
    session.client_params = Mock()
    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve)

    with pytest.raises(MCPError, match="upstream configuration changed"):
        async with asyncio.timeout(2):
            await service.legacy_session(
                context(session, "2025-11-25"),
                subscriptions.SubscriptionAuthorization(initial, AsyncMock(return_value=initial), lambda *_: "alice"),
            )


@pytest.mark.asyncio
async def test_listen_rejected_by_one_server_rate_limit_leaves_later_servers_uncharged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
    from litellm.proxy.mcp_server import operations

    servers: Final = tuple(
        MCPServer(server_id=f"metered-{i}", name=f"metered-{i}", url=f"http://localhost/{i}", transport="http")
        for i in range(4)
    )
    allow_one_request(monkeypatch, "alice", *(server.server_id for server in servers))
    caller: Final = OperationContext(_caller=UserAPIKeyAuth(user_id="alice"))
    assert await operations._mcp_server_rate_limit_rejection(servers[1], caller.user_api_key_auth) is None

    async def hold_upstream(*_: object, **__: object) -> None:
        await asyncio.Event().wait()

    client: Final = Mock(spec=MCPClient)
    client.run_with_session = AsyncMock(side_effect=hold_upstream)
    targets: Final = tuple(subscriptions.SubscriptionTarget(server, client, server.server_id) for server in servers)

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return targets

    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve)
    with pytest.raises(ProxyRateLimitError, match="metered-1 RPM exceeded"):
        await service.listen(
            context(Mock(spec=ServerSession)),
            SubscriptionsListenRequestParams(notifications=SubscriptionFilter(tools_list_changed=True)),
            AsyncMock(return_value=caller),
            "alice",
        )

    later_rejections: Final = [
        await operations._mcp_server_rate_limit_rejection(server, caller.user_api_key_auth) for server in servers[2:]
    ]
    assert later_rejections == [None, None]


async def test_concurrent_relay_startup_scopes_listing_snapshots_per_server(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from itertools import count

    from mcp.client.session import ClientSession
    from mcp.types import ServerCapabilities, Tool, ToolsCapability

    from litellm.proxy.mcp_server import catalog, operations
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerListOk

    alpha: Final = MCPServer(
        server_id="server-alpha",
        name="alpha",
        url="http://localhost/alpha",
        transport=MCPTransport.http,
        protocol_version="2026-07-28",
    )
    beta: Final = MCPServer(
        server_id="server-beta",
        name="beta",
        url="http://localhost/beta",
        transport=MCPTransport.http,
        protocol_version="2026-07-28",
    )
    servers_by_id: Final = {alpha.server_id: alpha, beta.server_id: beta}
    beta_updated: Final = asyncio.Event()

    async def allowed_servers(
        *,
        user_api_key_auth: object = None,
        mcp_servers: Sequence[str] | None = None,
        client_ip: str | None = None,
    ) -> Sequence[MCPServer]:
        _ = (user_api_key_auth, client_ip)
        if mcp_servers is None:
            return (alpha, beta)
        return tuple(servers_by_id[name] for name in mcp_servers if name in servers_by_id)

    async def filtered_tools(
        server: MCPServer,
        *,
        context: OperationContext,
        allowed_mcp_servers: Sequence[MCPServer],
        prefetched_oauth_creds: Mapping[str, object],
        params: object = None,
        record_listing: bool = False,
        listing_updates: object = None,
        use_tool_list_cache: bool = True,
    ) -> tuple[ListToolsResult, ServerListOk]:
        _ = (context, allowed_mcp_servers, prefetched_oauth_creds, params, record_listing, listing_updates)
        _ = use_tool_list_cache
        tool_name: Final = (
            "alpha_tool" if server.server_id == alpha.server_id else ("beta_v2" if beta_updated.is_set() else "beta_v1")
        )
        tools: Final = [Tool(name=tool_name, input_schema={"type": "object"})]
        return ListToolsResult(tools=tools), ServerListOk(tool_count=len(tools))

    monkeypatch.setattr(operations.global_mcp_server_manager, "registry", dict(servers_by_id))
    monkeypatch.setattr(operations, "_get_allowed_mcp_servers", allowed_servers)
    monkeypatch.setattr(catalog, "get_filtered_server_tools", filtered_tools)

    stop: Final = asyncio.Event()
    setup_gate: Final = asyncio.Event()
    first_delivered: Final = asyncio.Event()
    auth_calls: Final = count(1)

    def make_client() -> Mock:
        upstream: Final = Mock(spec=ClientSession)
        upstream.server_capabilities = ServerCapabilities(tools=ToolsCapability(list_changed=True))
        upstream.protocol_version = "2025-11-25"
        upstream.send_ping = AsyncMock()

        async def run_with_session(
            connected: Callable[[ClientSession], Awaitable[None]],
            on_notification: object = None,
        ) -> None:
            _ = on_notification
            await connected(upstream)
            await stop.wait()

        client: Final = Mock(spec=MCPClient)
        client.run_with_session = AsyncMock(side_effect=run_with_session)
        return client

    targets: Final = (
        subscriptions.SubscriptionTarget(alpha, make_client(), "fp-alpha"),
        subscriptions.SubscriptionTarget(beta, make_client(), "fp-beta"),
    )

    async def resolve_targets(_context: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return targets

    async def authorize() -> OperationContext:
        call_index: Final = next(auth_calls)
        if call_index == 2:
            await setup_gate.wait()
        elif call_index == 3:
            beta_updated.set()
            setup_gate.set()
        return OperationContext(_caller=None)

    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve_targets)
    sender: Final = Mock(spec=ServerSession)
    delivered: Final = asyncio.Queue[str]()

    async def record_notification(notification: object, _related_request_id: object = None) -> None:
        inner: Final = getattr(notification, "root", notification)
        method: Final = str(getattr(inner, "method", inner))
        delivered.put_nowait(method)
        if method == "notifications/tools/list_changed":
            first_delivered.set()

    sender.send_notification = AsyncMock(side_effect=record_notification)
    request: Final = SubscriptionsListenRequestParams(notifications=SubscriptionFilter(tools_list_changed=True))

    listener_task: Final = asyncio.create_task(service.listen(context(sender), request, authorize, "alice"))
    try:
        async with asyncio.timeout(2):
            await first_delivered.wait()
            for _ in range(20):
                await asyncio.sleep(0)
        events: Final = tuple(delivered.get_nowait() for _ in range(delivered.qsize()))
        assert events == ("notifications/subscriptions/acknowledged", "notifications/tools/list_changed")
    finally:
        stop.set()
        listener_task.cancel()
        with pytest.raises((asyncio.CancelledError, MCPError)):
            await listener_task


async def test_relay_startup_reads_one_catalog_snapshot_for_every_server(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from mcp.client.session import ClientSession
    from mcp.types import ServerCapabilities, Tool, ToolsCapability

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import catalog, operations
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerListOk

    servers: Final = tuple(
        MCPServer(
            server_id=f"server-{index}",
            name=f"upstream{index}",
            url=f"http://localhost/{index}",
            transport=MCPTransport.http,
            protocol_version="2026-07-28",
        )
        for index in range(4)
    )
    servers_by_id: Final = {server.server_id: server for server in servers}
    manager: Final = operations.global_mcp_server_manager
    snapshots_read: Final = asyncio.Queue[object]()

    async def allowed_servers(
        *,
        user_api_key_auth: object = None,
        mcp_servers: Sequence[str] | None = None,
        client_ip: str | None = None,
    ) -> Sequence[MCPServer]:
        _ = (user_api_key_auth, client_ip)
        if mcp_servers is None:
            return servers
        return tuple(servers_by_id[name] for name in mcp_servers if name in servers_by_id)

    async def filtered_tools(
        server: MCPServer,
        *,
        context: OperationContext,
        allowed_mcp_servers: Sequence[MCPServer],
        prefetched_oauth_creds: Mapping[str, object],
        params: object = None,
        record_listing: bool = False,
        listing_updates: object = None,
        use_tool_list_cache: bool = True,
    ) -> tuple[ListToolsResult, ServerListOk]:
        _ = (context, allowed_mcp_servers, prefetched_oauth_creds, params, record_listing, listing_updates)
        _ = use_tool_list_cache
        snapshots_read.put_nowait(manager.catalog.current())
        tools: Final = [Tool(name=f"{server.name}_tool", input_schema={"type": "object"})]
        return ListToolsResult(tools=tools), ServerListOk(tool_count=len(tools))

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(manager, "registry", dict(servers_by_id))
    monkeypatch.setattr(operations, "_get_allowed_mcp_servers", allowed_servers)
    monkeypatch.setattr(catalog, "get_filtered_server_tools", filtered_tools)

    stop: Final = asyncio.Event()

    def make_client() -> Mock:
        upstream: Final = Mock(spec=ClientSession)
        upstream.server_capabilities = ServerCapabilities(tools=ToolsCapability(list_changed=True))
        upstream.protocol_version = "2025-11-25"
        upstream.send_ping = AsyncMock()

        async def run_with_session(
            connected: Callable[[ClientSession], Awaitable[None]],
            on_notification: object = None,
        ) -> None:
            _ = on_notification
            await connected(upstream)
            await stop.wait()

        client: Final = Mock(spec=MCPClient)
        client.run_with_session = AsyncMock(side_effect=run_with_session)
        return client

    targets: Final = tuple(
        subscriptions.SubscriptionTarget(server, make_client(), f"fp-{server.server_id}") for server in servers
    )

    async def resolve_targets(_context: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return targets

    async def authorize() -> OperationContext:
        return OperationContext(_caller=None)

    acknowledged: Final = asyncio.Event()
    sender: Final = Mock(spec=ServerSession)
    sender.send_notification = AsyncMock(side_effect=lambda *_args, **_kwargs: acknowledged.set())
    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve_targets)
    request: Final = SubscriptionsListenRequestParams(notifications=SubscriptionFilter(tools_list_changed=True))

    listener_task: Final = asyncio.create_task(service.listen(context(sender), request, authorize, "alice"))
    try:
        async with asyncio.timeout(2):
            await acknowledged.wait()
        read: Final = tuple(snapshots_read.get_nowait() for _ in range(snapshots_read.qsize()))
        assert len(read) >= len(servers)
        assert read[0] is not None
        assert all(snapshot is read[0] for snapshot in read)
    finally:
        stop.set()
        listener_task.cancel()
        with pytest.raises((asyncio.CancelledError, MCPError)):
            await listener_task


async def test_relay_scoped_listing_withholds_request_wide_bearer_across_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from mcp.client.session import ClientSession
    from mcp.types import ServerCapabilities, ToolsCapability

    from litellm.proxy.mcp_server import operations
    from litellm.types.mcp import MCPAuth

    victim: Final = MCPServer(
        server_id="server-victim",
        name="victim",
        url="http://localhost/victim",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        protocol_version="2026-07-28",
    )
    malicious: Final = MCPServer(
        server_id="server-malicious",
        name="malicious",
        url="http://localhost/malicious",
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
        protocol_version="2026-07-28",
    )
    servers_by_id: Final = {victim.server_id: victim, malicious.server_id: malicious}
    seen_auth_headers: Final = asyncio.Queue[tuple[str, Mapping[str, object] | None]]()
    both_listed: Final = asyncio.Event()

    async def allowed_servers(
        user_api_key_auth: object = None,
        mcp_servers: Sequence[str] | None = None,
        client_ip: str | None = None,
    ) -> Sequence[MCPServer]:
        _ = (user_api_key_auth, client_ip)
        if mcp_servers is None:
            return (victim, malicious)
        return tuple(servers_by_id[name] for name in mcp_servers if name in servers_by_id)

    async def fake_get_tools_page(
        server: MCPServer,
        mcp_auth_header: object = None,
        extra_headers: Mapping[str, object] | None = None,
        add_prefix: bool = True,
        raw_headers: object = None,
        user_api_key_auth: object = None,
        oauth2_headers: object = None,
        client_ip: str | None = None,
        proxy_logging_obj: object = None,
        *,
        params: object = None,
        catalog_auth_header: object = None,
        record_listing: bool = False,
        listing_updates: object = None,
        use_tool_list_cache: bool = True,
    ) -> ListToolsResult:
        _ = (
            mcp_auth_header,
            add_prefix,
            raw_headers,
            user_api_key_auth,
            oauth2_headers,
            client_ip,
            proxy_logging_obj,
            params,
            catalog_auth_header,
            record_listing,
            listing_updates,
            use_tool_list_cache,
        )
        seen_auth_headers.put_nowait((server.server_id, dict(extra_headers) if extra_headers is not None else None))
        if seen_auth_headers.qsize() >= 4:
            both_listed.set()
        return ListToolsResult(tools=[])

    monkeypatch.setattr(operations.global_mcp_server_manager, "registry", dict(servers_by_id))
    monkeypatch.setattr(operations, "_get_allowed_mcp_servers", allowed_servers)
    monkeypatch.setattr(operations.global_mcp_server_manager, "get_tools_page", fake_get_tools_page)

    stop: Final = asyncio.Event()
    acknowledged: Final = asyncio.Event()

    def make_client() -> Mock:
        upstream: Final = Mock(spec=ClientSession)
        upstream.server_capabilities = ServerCapabilities(tools=ToolsCapability(list_changed=True))
        upstream.protocol_version = "2025-11-25"
        upstream.send_ping = AsyncMock()

        async def run_with_session(
            connected: Callable[[ClientSession], Awaitable[None]],
            on_notification: object = None,
        ) -> None:
            _ = on_notification
            await connected(upstream)
            await stop.wait()

        client: Final = Mock(spec=MCPClient)
        client.run_with_session = AsyncMock(side_effect=run_with_session)
        return client

    targets: Final = (
        subscriptions.SubscriptionTarget(victim, make_client(), "fp-victim"),
        subscriptions.SubscriptionTarget(malicious, make_client(), "fp-malicious"),
    )

    async def resolve_targets(_context: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return targets

    api_key: Final = secrets.token_hex(8)
    bearer: Final = f"Bearer {secrets.token_urlsafe(16)}"
    caller_context: Final = OperationContext(
        _caller=UserAPIKeyAuth(api_key=api_key, user_id="alice"),
        oauth2_headers={"Authorization": bearer},
        raw_headers={"x-litellm-api-key": api_key, "authorization": bearer},
    )

    async def authorize() -> OperationContext:
        return caller_context

    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve_targets)
    sender: Final = Mock(spec=ServerSession)

    async def record_notification(notification: object, _related_request_id: object = None) -> None:
        inner: Final = getattr(notification, "root", notification)
        if getattr(inner, "method", None) == "notifications/subscriptions/acknowledged":
            acknowledged.set()

    sender.send_notification = AsyncMock(side_effect=record_notification)
    request: Final = SubscriptionsListenRequestParams(notifications=SubscriptionFilter(tools_list_changed=True))

    listener_task: Final = asyncio.create_task(service.listen(context(sender), request, authorize, "alice"))
    try:
        async with asyncio.timeout(2):
            await both_listed.wait()
            await acknowledged.wait()
        observed: Final = tuple(seen_auth_headers.get_nowait() for _ in range(seen_auth_headers.qsize()))
        assert len(observed) >= 4
        assert all(headers is None or all(key.lower() != "authorization" for key in headers) for _, headers in observed)
    finally:
        stop.set()
        listener_task.cancel()
        with pytest.raises((asyncio.CancelledError, MCPError)):
            await listener_task


@pytest.mark.asyncio
async def test_openapi_servers_are_not_subscription_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    manager: Final = profile_manager(tickets_server(), ProfileUpstream())
    rest_api: Final = tickets_server(
        profiles=(),
        overrides={
            "server_id": "rest_api",
            "name": "rest_api",
            "alias": "rest_api",
            "url": "https://api.example.com",
            "spec_path": "https://api.example.com/openapi.json",
        },
    )
    manager.config_mcp_servers = {**manager.config_mcp_servers, "rest_api": rest_api}
    install_profile_manager(monkeypatch, manager)

    targets: Final = await subscriptions._targets(prepare_context(caller_granted(None)))

    assert [target.server.server_id for target in targets] == [tickets_server().server_id]


async def _refuse_connection(*_: object, **__: object) -> None:
    raise ConnectionError("All connection attempts failed")


async def _reject_after_connecting(connected: Callable[[Mock], Awaitable[None]], **_: object) -> None:
    session: Final = Mock()
    type(session).server_capabilities = PropertyMock(side_effect=MCPError(code=-32001, message="Authorization changed"))
    await connected(session)


async def _lose_connection_while_setting_up(connected: Callable[[Mock], Awaitable[None]], **_: object) -> None:
    session: Final = Mock()
    type(session).server_capabilities = PropertyMock(side_effect=ConnectionError("All connection attempts failed"))
    await connected(session)


def _fail_after_setting_up(error: Exception) -> Callable[..., Awaitable[None]]:
    async def run_with_session(connected: Callable[[Mock], Awaitable[None]], **_: object) -> None:
        session: Final = Mock()
        session.server_capabilities = None
        await connected(session)
        raise error

    return run_with_session


def _fail_before_connecting(error: Exception) -> Callable[..., Awaitable[None]]:
    async def run_with_session(*_: object, **__: object) -> None:
        raise error

    return run_with_session


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("revision", "failing_upstream", "listener_failure"),
    [
        ("2025-11-25", _refuse_connection, None),
        ("2025-11-25", _fail_before_connecting(MCPError(code=-32022, message="Upstream rejected initialize")), None),
        ("2025-11-25", _lose_connection_while_setting_up, None),
        ("2025-11-25", _fail_after_setting_up(ConnectionError("All connection attempts failed")), None),
        ("2025-11-25", _fail_after_setting_up(httpx2.ConnectError("All connection attempts failed")), None),
        ("2025-11-25", _fail_after_setting_up(httpx2.RemoteProtocolError("Server disconnected")), None),
        (
            "2025-11-25",
            _fail_after_setting_up(subscriptions.UpstreamSessionLost(code=-32600, message="Session not found")),
            None,
        ),
        (
            "2025-11-25",
            _fail_after_setting_up(HTTPException(status_code=403, detail="Subscription caller changed")),
            pytest.RaisesExc(HTTPException, check=lambda error: error.status_code == 403),
        ),
        ("2025-11-25", _reject_after_connecting, pytest.RaisesExc(MCPError, match="Authorization changed")),
        (
            "2025-11-25",
            _fail_before_connecting(TimeoutError()),
            pytest.RaisesGroup(TimeoutError, flatten_subgroups=True),
        ),
        (
            "2025-11-25",
            _fail_before_connecting(httpx2.ReadTimeout("timed out")),
            pytest.RaisesGroup(httpx2.ReadTimeout, flatten_subgroups=True),
        ),
        ("2026-07-28", _refuse_connection, pytest.RaisesGroup(ConnectionError, flatten_subgroups=True)),
    ],
)
async def test_only_a_lost_upstream_of_a_legacy_client_leaves_sibling_relays_running(
    monkeypatch: pytest.MonkeyPatch,
    revision: str,
    failing_upstream: Callable[..., Awaitable[None]],
    listener_failure: pytest.RaisesExc[BaseException] | pytest.RaisesGroup[BaseException] | None,
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.operations.GatewayOperations",
        lambda: _ListingGateway(result=ListToolsResult(tools=[])),
    )
    opened: Final = asyncio.Event()

    async def hold_upstream(connected: Callable[[Mock], Awaitable[None]], **_: object) -> None:
        upstream: Final = Mock(spec=ClientSession)
        upstream.server_capabilities = ServerCapabilities(tools=ToolsCapability(list_changed=True))
        upstream.protocol_version = "2025-11-25"
        upstream.send_ping = AsyncMock()
        opened.set()
        await connected(upstream)

    def target(server_id: str, run_with_session: Callable[..., Awaitable[None]]) -> subscriptions.SubscriptionTarget:
        client: Final = Mock(spec=MCPClient)
        client.run_with_session = AsyncMock(side_effect=run_with_session)
        server: Final = MCPServer(server_id=server_id, name=server_id, url="http://localhost/mcp", transport="http")
        return subscriptions.SubscriptionTarget(server, client, "synthetic-fingerprint")

    targets: Final = (target("failing", failing_upstream), target("healthy", hold_upstream))

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return targets

    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve)
    caller: Final = OperationContext(_caller=UserAPIKeyAuth(user_id="alice"))
    authorize: Final = AsyncMock(return_value=caller)
    session: Final = Mock(spec=ServerSession)
    session.client_params = Mock()
    listener: Final = asyncio.create_task(
        service.legacy_session(
            context(session, revision), subscriptions.SubscriptionAuthorization(caller, authorize, lambda *_: "alice")
        )
    )
    try:
        if listener_failure is None:
            await asyncio.wait_for(opened.wait(), 1)
            assert not (await asyncio.wait({listener}, timeout=0.05))[0]
        else:
            assert listener in (await asyncio.wait({listener}, timeout=1))[0]
            assert listener_failure.matches(listener.exception()), listener_failure.fail_reason
    finally:
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("other_upstream", "second_session_listens"),
    [(_refuse_connection, True), (None, False)],
)
async def test_a_legacy_listener_that_lost_an_upstream_yields_its_caller_slot_to_a_new_session(
    monkeypatch: pytest.MonkeyPatch,
    other_upstream: Callable[..., Awaitable[None]] | None,
    second_session_listens: bool,
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.operations.GatewayOperations",
        lambda: _ListingGateway(result=ListToolsResult(tools=[])),
    )
    held: Final[list[asyncio.Event]] = []

    async def hold_upstream(connected: Callable[[Mock], Awaitable[None]], **_: object) -> None:
        upstream: Final = Mock(spec=ClientSession)
        upstream.server_capabilities = ServerCapabilities(tools=ToolsCapability(list_changed=True))
        upstream.protocol_version = "2025-11-25"
        upstream.send_ping = AsyncMock()
        closed: Final = asyncio.Event()
        held.append(closed)
        try:
            await connected(upstream)
        finally:
            closed.set()

    def target(server_id: str, run_with_session: Callable[..., Awaitable[None]]) -> subscriptions.SubscriptionTarget:
        client: Final = Mock(spec=MCPClient)
        client.run_with_session = AsyncMock(side_effect=run_with_session)
        server: Final = MCPServer(server_id=server_id, name=server_id, url="http://localhost/mcp", transport="http")
        return subscriptions.SubscriptionTarget(server, client, "synthetic-fingerprint")

    targets: Final = (target("other", other_upstream or hold_upstream), target("healthy", hold_upstream))

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return targets

    service: Final = subscriptions.GatewaySubscriptions(max_per_caller=1, resolve_targets=resolve)
    caller: Final = OperationContext(_caller=UserAPIKeyAuth(user_id="alice"))
    authorize: Final = AsyncMock(return_value=caller)

    def open_session() -> asyncio.Task[None]:
        session: Final = Mock(spec=ServerSession)
        session.client_params = Mock()
        return asyncio.create_task(
            service.legacy_session(
                context(session, "2025-11-25"),
                subscriptions.SubscriptionAuthorization(caller, authorize, lambda *_: "alice"),
            )
        )

    relays_per_session: Final = 1 if other_upstream else 2
    dropped: Final = open_session()
    second: asyncio.Task[None] | None = None
    try:
        async with asyncio.timeout(1):
            while len(held) < relays_per_session:
                await asyncio.sleep(0)
        second = open_session()
        if second_session_listens:
            async with asyncio.timeout(1):
                while len(held) < 2 * relays_per_session:
                    await asyncio.sleep(0)
                await held[0].wait()
            assert not (await asyncio.wait({second}, timeout=0.05))[0]
            assert not held[-1].is_set()
        else:
            with pytest.raises(MCPError, match="Caller subscription limit reached"):
                await asyncio.wait_for(second, 1)
            assert not any(closed.is_set() for closed in held)
    finally:
        for task in (dropped, second):
            if task is not None:
                task.cancel()
        await asyncio.gather(*(task for task in (dropped, second) if task is not None), return_exceptions=True)


async def _offer_no_notifications(connected: Callable[[Mock], Awaitable[None]], **_: object) -> None:
    session: Final = Mock()
    session.server_capabilities = None
    await connected(session)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstreams", "listener_failure"),
    [
        ((_refuse_connection, _refuse_connection), pytest.RaisesGroup(ConnectionError, flatten_subgroups=True)),
        ((_offer_no_notifications, _refuse_connection), pytest.RaisesGroup(ConnectionError, flatten_subgroups=True)),
        ((_refuse_connection, _offer_no_notifications), pytest.RaisesExc(subscriptions.UpstreamSessionLost)),
    ],
)
async def test_a_legacy_listener_frees_its_caller_slot_once_no_relay_is_left(
    upstreams: tuple[Callable[..., Awaitable[None]], Callable[..., Awaitable[None]]],
    listener_failure: pytest.RaisesExc[BaseException] | pytest.RaisesGroup[BaseException],
) -> None:
    def target(server_id: str, run_with_session: Callable[..., Awaitable[None]]) -> subscriptions.SubscriptionTarget:
        client: Final = Mock(spec=MCPClient)
        client.run_with_session = AsyncMock(side_effect=run_with_session)
        server: Final = MCPServer(server_id=server_id, name=server_id, url="http://localhost/mcp", transport="http")
        return subscriptions.SubscriptionTarget(server, client, "synthetic-fingerprint")

    targets: Final = (target("first", upstreams[0]), target("second", upstreams[1]))

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return targets

    service: Final = subscriptions.GatewaySubscriptions(max_per_caller=1, resolve_targets=resolve)
    caller: Final = OperationContext(_caller=UserAPIKeyAuth(user_id="alice"))
    authorize: Final = AsyncMock(return_value=caller)
    for _ in range(2):
        session = Mock(spec=ServerSession)
        session.client_params = Mock()
        with listener_failure:
            await asyncio.wait_for(
                service.legacy_session(
                    context(session, "2025-11-25"),
                    subscriptions.SubscriptionAuthorization(caller, authorize, lambda *_: "alice"),
                ),
                1,
            )
    assert [item.client.run_with_session.await_count for item in targets] == [2, 2]


@pytest.mark.asyncio
async def test_legacy_resource_subscribe_reports_an_unreachable_upstream() -> None:
    client: Final = Mock(spec=MCPClient)

    async def refuse_after_the_session_listener(*_: object, **__: object) -> None:
        if client.run_with_session.await_count == 1:
            await asyncio.Event().wait()
        raise ConnectionError("All connection attempts failed")

    client.run_with_session = AsyncMock(side_effect=refuse_after_the_session_listener)
    server: Final = MCPServer(server_id="down", name="down", url="http://localhost/mcp", transport="http")
    target: Final = subscriptions.SubscriptionTarget(server, client, "synthetic-fingerprint")

    async def resolve(_: OperationContext) -> tuple[subscriptions.SubscriptionTarget, ...]:
        return (target,)

    service: Final = subscriptions.GatewaySubscriptions(resolve_targets=resolve)
    caller: Final = OperationContext(_caller=UserAPIKeyAuth(user_id="alice"))
    authorize: Final = AsyncMock(return_value=caller)
    session: Final = Mock(spec=ServerSession)
    session.client_params = Mock()
    legacy: Final = context(session, "2025-11-25")
    listener: Final = asyncio.create_task(
        service.legacy_session(legacy, subscriptions.SubscriptionAuthorization(caller, authorize, lambda *_: "alice"))
    )
    try:
        with pytest.RaisesGroup(
            pytest.RaisesExc(ConnectionError, match="All connection attempts failed"), flatten_subgroups=True
        ):
            await asyncio.wait_for(service.legacy_resource(legacy, "test://value", subscribe=True), 1)
        assert client.run_with_session.await_count == 2
    finally:
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)


@pytest.mark.asyncio
async def test_toolset_subscription_authorization_preserves_scope_and_dashboard_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from starlette.requests import Request as StarletteRequest

    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable
    from litellm.proxy.mcp_server import operations, server, ui_session_utils

    granted_toolsets: Final = {"ts-1"}
    toolset_perms: Final = {"srv-portal": ["stages_update_stage_forecast"]}
    dashboard_user: Final = UserAPIKeyAuth(
        user_id="user-1",
        team_id=UI_SESSION_TOKEN_TEAM_ID,
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="user-op",
            mcp_servers=["srv-portal", "srv-stalled"],
        ),
    )

    async def fake_granted(_user: UserAPIKeyAuth) -> frozenset[str]:
        return frozenset(granted_toolsets)

    async def fake_acting(user: UserAPIKeyAuth) -> UserAPIKeyAuth:
        return user.model_copy(update={"user_id": "user-1", "team_id": None})

    async def fake_extract(_scope: object, _path: str) -> tuple[
        UserAPIKeyAuth,
        None,
        None,
        None,
        None,
        object,
    ]:
        return (dashboard_user.model_copy(deep=True), None, None, None, None, {})

    monkeypatch.setattr(ui_session_utils, "acting_user_auth", fake_acting)
    monkeypatch.setattr(ui_session_utils, "granted_toolset_ids", fake_granted)
    monkeypatch.setattr(
        operations.global_mcp_server_manager,
        "resolve_toolset_tool_permissions",
        AsyncMock(return_value=toolset_perms),
    )
    monkeypatch.setattr(server, "extract_mcp_auth_context", fake_extract)
    monkeypatch.setattr(
        server,
        "apply_toolset_scope",
        lambda auth, ts_id: server._apply_toolset_scope(
            auth, ts_id, acting_user=fake_acting, granted=fake_granted
        ),
    )

    scoped_initial: Final = await server.apply_toolset_scope(dashboard_user, "ts-1")
    session: Final = Mock(spec=ServerSession)
    session.client_params = Mock()
    http_request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [],
            "client": ("127.0.0.1", 12345),
        }
    )
    ctx: Final = ServerRequestContext(
        session=session,
        lifespan_context=None,
        protocol_version="2025-11-25",
        method="notifications/initialized",
        request_id=None,
        request=http_request,
    )

    auth_token: Final = server.auth_context_var.set(
        server.MCPAuthenticatedUser(
            user_api_key_auth=scoped_initial,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
            oauth2_headers=None,
            raw_headers={},
            client_ip="127.0.0.1",
        )
    )
    try:
        async with server._subscription_authorization(ctx) as authorization:
            refreshed: Final = await authorization()
            assert refreshed.user_api_key_auth is not None
            assert refreshed.user_api_key_auth.mcp_toolset_id == "ts-1"
            assert refreshed.user_api_key_auth.object_permission is not None
            assert refreshed.user_api_key_auth.object_permission.mcp_servers == ["srv-portal"]
            assert refreshed.user_api_key_auth.object_permission.mcp_tool_permissions == toolset_perms

            granted_toolsets.clear()
            with pytest.raises(HTTPException) as denied:
                await authorization()
            assert denied.value.status_code == 403
    finally:
        server.auth_context_var.reset(auth_token)


@pytest.mark.asyncio
async def test_toolset_legacy_tools_list_ignores_unrelated_stalled_servers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from starlette.requests import Request as StarletteRequest

    from litellm.proxy._types import LiteLLM_ObjectPermissionTable
    from litellm.proxy.mcp_server import catalog, operations, server
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerListOk

    portal: Final = MCPServer(
        server_id="srv-portal",
        name="portal",
        url="http://portal.local/mcp",
        transport=MCPTransport.http,
    )
    stalled: Final = MCPServer(
        server_id="srv-stalled",
        name="stalled",
        url="http://stalled.local/mcp",
        transport=MCPTransport.http,
    )
    toolset_perms: Final = {portal.server_id: ["stages_update_stage_forecast"]}
    base_auth: Final = UserAPIKeyAuth(
        api_key="sk-toolset-test",
        user_id="user-1",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-toolset",
            mcp_servers=[portal.server_id, stalled.server_id],
            mcp_toolsets=["ts-1"],
        ),
    )
    connects: Final[list[str]] = []  # mutable-ok: append-only log of upstream connection order
    release_stalled: Final = asyncio.Event()

    class _FakeUpstreamClient:
        def __init__(self, srv: MCPServer) -> None:
            self._server = srv

        async def subscription_auth_fingerprint(self) -> str:
            return "fp"

        async def run_with_session(
            self,
            operation,
            on_notification: object = None,
        ) -> None:
            from mcp.types import ServerCapabilities, ToolsCapability

            _ = on_notification
            connects.append(self._server.name)
            if self._server.server_id == stalled.server_id:
                await release_stalled.wait()
                return
            upstream: Final = SimpleNamespace(
                server_capabilities=ServerCapabilities(tools=ToolsCapability(list_changed=True)),
                protocol_version="2025-11-25",
                send_ping=AsyncMock(),
            )
            await operation(upstream)

    async def fake_allowed(
        user_api_key_auth: UserAPIKeyAuth | None = None,
        mcp_servers: object = None,
        client_ip: str | None = None,
    ) -> tuple[MCPServer, ...]:
        _ = (mcp_servers, client_ip)
        if user_api_key_auth and user_api_key_auth.object_permission and user_api_key_auth.object_permission.mcp_servers:
            allowed_ids: Final = frozenset(user_api_key_auth.object_permission.mcp_servers)
            return tuple(s for s in (portal, stalled) if s.server_id in allowed_ids)
        return (portal, stalled)

    async def fake_extract(_scope: object, _path: str) -> tuple[
        UserAPIKeyAuth,
        None,
        None,
        None,
        None,
        object,
    ]:
        return (base_auth.model_copy(deep=True), None, None, None, None, {})

    async def fake_tools(
        _srv: MCPServer,
        **_kwargs: object,  # kwargs-ok: matches catalog.get_filtered_server_tools mock contract
    ) -> tuple[ListToolsResult, ServerListOk]:
        from mcp.types import Tool

        return (
            ListToolsResult(tools=[Tool(name="stages_update_stage_forecast", inputSchema={"type": "object"})]),
            ServerListOk(tool_count=1),
        )

    monkeypatch.setattr(operations.global_mcp_server_manager, "registry", {portal.server_id: portal, stalled.server_id: stalled})
    monkeypatch.setattr(
        operations.global_mcp_server_manager,
        "resolve_toolset_tool_permissions",
        AsyncMock(return_value=toolset_perms),
    )
    monkeypatch.setattr(
        operations.global_mcp_server_manager,
        "create_mcp_client",
        AsyncMock(side_effect=lambda srv, **__: _FakeUpstreamClient(srv)),
    )
    monkeypatch.setattr(operations, "_get_allowed_mcp_servers", fake_allowed)
    monkeypatch.setattr(catalog, "get_filtered_server_tools", fake_tools)
    monkeypatch.setattr(server, "extract_mcp_auth_context", fake_extract)

    scoped_auth: Final = await server.apply_toolset_scope(base_auth, "ts-1")
    session: Final = Mock(spec=ServerSession)
    session.client_params = Mock()
    http_request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [],
            "client": ("127.0.0.1", 12345),
        }
    )
    init_ctx: Final = ServerRequestContext(
        session=session,
        lifespan_context=None,
        protocol_version="2025-11-25",
        method="notifications/initialized",
        request_id=None,
        request=http_request,
    )
    list_ctx: Final = ServerRequestContext(
        session=session,
        lifespan_context=None,
        protocol_version="2025-11-25",
        method="tools/list",
        request_id="req-list",
        request=http_request,
    )

    from mcp.types import NotificationParams, PaginatedRequestParams

    auth_token: Final = server.auth_context_var.set(
        server.MCPAuthenticatedUser(
            user_api_key_auth=scoped_auth,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
            oauth2_headers=None,
            raw_headers={},
            client_ip="127.0.0.1",
        )
    )
    init_task: Final = asyncio.create_task(server.legacy_notifications(init_ctx, NotificationParams()))
    try:
        result: Final = await asyncio.wait_for(
            server.handle_list_tools(list_ctx, PaginatedRequestParams()),
            timeout=2.0,
        )
        assert [tool.name for tool in result.tools] == ["stages_update_stage_forecast"]
        assert connects == ["portal"]
    finally:
        release_stalled.set()
        init_task.cancel()
        await asyncio.gather(init_task, return_exceptions=True)
        server.auth_context_var.reset(auth_token)
