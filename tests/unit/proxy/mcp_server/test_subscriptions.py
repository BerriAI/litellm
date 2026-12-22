import asyncio
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, Mock, PropertyMock

import httpx2
import pytest
from fastapi import HTTPException
from mcp import MCPError
from mcp.server.context import ServerRequestContext
from mcp.server.session import ServerSession
from mcp.server.subscriptions import ListenHandler
from mcp.shared.subscriptions import PromptsListChanged, ToolsListChanged
from mcp.types import (
    INVALID_REQUEST,
    REQUEST_TIMEOUT,
    ListToolsRequest,
    ListToolsResult,
    SubscriptionFilter,
    SubscriptionsListenRequestParams,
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


def allow_one_request(monkeypatch: pytest.MonkeyPatch, user_id: str, server_id: str) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

    windows: Final = {(user_id, server_id): asyncio.Semaphore(1)}

    async def enforce(user: UserAPIKeyAuth | None, server: MCPServer) -> None:
        window: Final = windows[(user.user_id if user is not None else None, server.server_id)]
        if window.locked():
            raise ProxyRateLimitError(detail=f"{server_id} RPM exceeded")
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
    ("revision", "failing_upstream", "healthy_relay_survives"),
    [
        ("2025-11-25", _refuse_connection, True),
        ("2025-11-25", _fail_before_connecting(MCPError(code=-32022, message="Upstream rejected initialize")), True),
        ("2025-11-25", _lose_connection_while_setting_up, True),
        ("2025-11-25", _fail_after_setting_up(ConnectionError("All connection attempts failed")), True),
        ("2025-11-25", _fail_after_setting_up(httpx2.ConnectError("All connection attempts failed")), True),
        ("2025-11-25", _fail_after_setting_up(httpx2.RemoteProtocolError("Server disconnected")), True),
        (
            "2025-11-25",
            _fail_after_setting_up(subscriptions.UpstreamSessionLost(code=-32600, message="Session not found")),
            True,
        ),
        (
            "2025-11-25",
            _fail_after_setting_up(HTTPException(status_code=403, detail="Subscription caller changed")),
            False,
        ),
        ("2025-11-25", _reject_after_connecting, False),
        ("2025-11-25", _fail_before_connecting(TimeoutError()), False),
        ("2025-11-25", _fail_before_connecting(httpx2.ReadTimeout("timed out")), False),
        ("2026-07-28", _refuse_connection, False),
    ],
)
async def test_only_a_lost_upstream_of_a_legacy_client_leaves_sibling_relays_running(
    revision: str, failing_upstream: Callable[..., Awaitable[None]], healthy_relay_survives: bool
) -> None:
    opened: Final = asyncio.Event()

    async def hold_upstream(*_: object, **__: object) -> None:
        opened.set()
        await asyncio.Event().wait()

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
        if healthy_relay_survives:
            await asyncio.wait_for(opened.wait(), 1)
            assert not (await asyncio.wait({listener}, timeout=0.05))[0]
        else:
            with pytest.raises(BaseException, match="unhandled errors in a TaskGroup"):
                await asyncio.wait_for(listener, 1)
    finally:
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)


async def _offer_no_notifications(connected: Callable[[Mock], Awaitable[None]], **_: object) -> None:
    session: Final = Mock()
    session.server_capabilities = None
    await connected(session)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstreams",
    [
        (_refuse_connection, _refuse_connection),
        (_offer_no_notifications, _refuse_connection),
        (_refuse_connection, _offer_no_notifications),
    ],
)
async def test_a_legacy_listener_frees_its_caller_slot_once_no_relay_is_left(
    upstreams: tuple[Callable[..., Awaitable[None]], Callable[..., Awaitable[None]]],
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
        with pytest.RaisesGroup(
            pytest.RaisesExc((ConnectionError, subscriptions.UpstreamSessionLost)), flatten_subgroups=True
        ):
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
