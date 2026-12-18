import asyncio
import hashlib
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Coroutine, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from itertools import chain
from typing import Final, NoReturn

import anyio
from anyio.abc import TaskGroup, TaskStatus
from fastapi import HTTPException
from mcp import ClientSession, MCPError
from mcp.client.subscriptions import listen
from mcp.server.context import ServerRequestContext
from mcp.server.session import ServerSession
from mcp.server.subscriptions import InMemorySubscriptionBus, ListenHandler
from mcp.shared.subscriptions import (
    PromptsListChanged,
    ResourcesListChanged,
    ResourceUpdated,
    ServerEvent,
    ToolsListChanged,
    event_from_wire,
    event_matches,
    event_to_notification,
)
from mcp.types import (
    EmptyResult,
    ListPromptsRequest,
    ListPromptsResult,
    ListResourcesRequest,
    ListToolsRequest,
    ListToolsResult,
    PaginatedRequestParams,
    PromptsCapability,
    RequestId,
    ResourcesCapability,
    ServerCapabilities,
    ServerNotification,
    SubscribeRequest,
    SubscribeRequestParams,
    SubscriptionFilter,
    SubscriptionsListenRequestParams,
    SubscriptionsListenResult,
    ToolsCapability,
    UnsubscribeRequest,
    UnsubscribeRequestParams,
)

from litellm._logging import verbose_logger
from litellm.constants import MCP_TOOL_LISTING_MAX_PAGES, MCP_TOOL_LISTING_TIMEOUT
from litellm.mcp_client.client import MCPClient
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.mcp_server import operations
from litellm.proxy.mcp_server.auth_profile_selection import (
    raise_unusable_profile,
    resolve_effective_servers,
)
from litellm.proxy.mcp_server.catalog import (
    ToolListingFailedOutright,
    wire_page_has_failure,
)
from litellm.proxy.mcp_server.catalog import (
    _configuration_identity as configuration_identity,  # pyright: ignore[reportPrivateUsage]  # reuse catalog-owned configuration identity without treating discovered metadata as configuration
)
from litellm.proxy.mcp_server.contracts import CatalogRead, OperationContext
from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
from litellm.proxy.mcp_server.upstream import checks_forwarded_token
from litellm.types.mcp import MCP_LEGACY_VERSIONS
from litellm.types.mcp_server.mcp_server_manager import MCPServer


class SubscriptionAuthorization:
    def __init__(
        self,
        initial: OperationContext,
        refresh: Callable[[], Awaitable[OperationContext]],
        fingerprint: Callable[[UserAPIKeyAuth | None, Mapping[str, str] | None, str | None], str],
    ) -> None:
        self._refresh = refresh
        self._fingerprint = fingerprint
        self.owner = self._owner(initial)
        self._identity = self._caller(initial)

    def _owner(self, context: OperationContext) -> str:
        return self._fingerprint(context.user_api_key_auth, dict(context.oauth2_headers or {}), context.client_ip)

    @staticmethod
    def _caller(context: OperationContext) -> tuple[str | None, str | None, str | None, str | None] | None:
        caller: Final = context.user_api_key_auth
        return (caller.user_id, caller.team_id, caller.org_id, caller.end_user_id) if caller is not None else None

    def matches(self, context: OperationContext) -> bool:
        return self._caller(context) == self._identity and self._owner(context) == self.owner

    async def __call__(self) -> OperationContext:
        fresh: Final = await self._refresh()
        if not self.matches(fresh):
            raise HTTPException(status_code=403, detail="Subscription caller changed")
        return fresh


def _supported_notifications(requested: SubscriptionFilter, capabilities: ServerCapabilities) -> SubscriptionFilter:
    return SubscriptionFilter(
        tools_list_changed=bool(requested.tools_list_changed and capabilities.tools and capabilities.tools.list_changed)
        or None,
        prompts_list_changed=bool(
            requested.prompts_list_changed and capabilities.prompts and capabilities.prompts.list_changed
        )
        or None,
        resources_list_changed=bool(
            requested.resources_list_changed and capabilities.resources and capabilities.resources.list_changed
        )
        or None,
        resource_subscriptions=list(requested.resource_subscriptions or ())
        if capabilities.resources and capabilities.resources.subscribe
        else None,
    )


class LegacyNotifications:
    def __init__(self, *, max_buffered_events: int = 128) -> None:
        self.honored = SubscriptionFilter()
        self._session: ClientSession | None = None
        self._events: Final[asyncio.Queue[ServerEvent | MCPError]] = asyncio.Queue(max_buffered_events)

    async def receive(self, notification: ServerNotification) -> None:
        event: Final = event_from_wire(
            notification.method,
            notification.params.model_dump(by_alias=True) if notification.params is not None else None,
        )
        if event is None or not event_matches(
            self.honored, frozenset(self.honored.resource_subscriptions or ()), event
        ):
            return
        self.publish(event)

    def publish(self, event: ServerEvent) -> None:
        try:
            self._events.put_nowait(event)
        except asyncio.QueueFull:
            self._events.get_nowait()
            self._events.put_nowait(MCPError(code=-32001, message="Legacy notification buffer overflow; refresh"))

    def __aiter__(self) -> "LegacyNotifications":
        return self

    async def __anext__(self) -> ServerEvent:
        while True:
            with anyio.move_on_after(15 if self._session is not None else float("inf")) as idle:
                event = await self._events.get()
                if isinstance(event, MCPError):
                    raise event
                return event
            if idle.cancel_called and self._session is not None:
                await self._session.send_ping()

    @asynccontextmanager
    async def listen(
        self, session: ClientSession, requested: SubscriptionFilter
    ) -> AsyncGenerator["LegacyNotifications"]:
        self._session = session
        capabilities: Final = session.server_capabilities or ServerCapabilities()
        self.honored = _supported_notifications(requested, capabilities)
        cleanup: Final = AsyncExitStack()
        try:
            for uri in self.honored.resource_subscriptions or ():
                await session.send_request(SubscribeRequest(params=SubscribeRequestParams(uri=uri)), EmptyResult)
                cleanup.push_async_callback(
                    session.send_request, UnsubscribeRequest(params=UnsubscribeRequestParams(uri=uri)), EmptyResult
                )
            yield self
        finally:
            with anyio.move_on_after(5, shield=True):
                await cleanup.aclose()
            self._session = None


@dataclass(frozen=True)
class SubscriptionTarget:
    server: MCPServer
    client: MCPClient
    credential: str


class _AuthorizedSession(ServerSession):
    def __init__(self, session: ServerSession, authorize: Callable[[], Awaitable[OperationContext]]) -> None:
        self._session = session
        self._authorize = authorize

    async def send_notification(
        self, notification: ServerNotification, related_request_id: RequestId | None = None
    ) -> None:
        await self._authorize()
        await self._session.send_notification(notification, related_request_id)


class _ListenerBus(InMemorySubscriptionBus):
    def __init__(self) -> None:
        super().__init__()
        self.ready = asyncio.Event()

    def subscribe(self, listener: Callable[[ServerEvent], None]) -> Callable[[], None]:
        unsubscribe: Final = super().subscribe(listener)
        self.ready.set()
        return unsubscribe


class _SubscriptionTargets(tuple[SubscriptionTarget, ...]):
    has_refusals: bool

    def __new__(cls, items: tuple[SubscriptionTarget, ...], *, has_refusals: bool = False) -> "_SubscriptionTargets":
        instance: Final = super().__new__(cls, items)
        instance.has_refusals = has_refusals
        return instance


async def _targets(context: OperationContext, *, allow_partial_refusal: bool = True) -> tuple[SubscriptionTarget, ...]:
    manager: Final = operations.global_mcp_server_manager
    auth, token, servers, server_headers, oauth_headers, headers, ip = context.legacy_auth()
    async with manager.catalog.operation():
        authorized: Final = await operations._get_allowed_mcp_servers(auth, servers, ip)
        resolutions: Final = await resolve_effective_servers(
            authorized,
            auth,
            preflight_token=False,
        )
        if resolutions.left_out:
            raise_unusable_profile(resolutions.left_out[0][1])
        from litellm.proxy.mcp_server.artifact_tools import BuiltinArtifactsServer

        allowed: Final = tuple(
            server for server in resolutions.usable if not isinstance(server, BuiltinArtifactsServer)
        )

        async def prepare(server: MCPServer) -> SubscriptionTarget | MCPUpstreamAuthError:
            server_auth, extra = operations._prepare_mcp_server_headers(
                server=server,
                mcp_server_auth_headers=server_headers,
                mcp_auth_header=token,
                oauth2_headers=oauth_headers,
                raw_headers=headers,
                user_api_key_auth=auth,
                scope_servers=list(authorized),
            )
            try:
                client: Final = await manager.create_mcp_client(
                    server,
                    mcp_auth_header=server_auth,
                    extra_headers={**(extra or {}), **(server.static_headers or {})},
                    stdio_env=manager.build_stdio_env(server, headers),
                    subject_token=manager._obo_subject_token(server, headers, auth),  # pyright: ignore[reportPrivateUsage]  # reuse the manager-owned OBO policy
                    user_api_key_auth=auth,
                    raw_headers=headers,
                    client_ip=ip,
                )
            except MCPUpstreamAuthError as refusal:
                if not checks_forwarded_token(server):
                    raise
                return refusal
            return SubscriptionTarget(server, client, await client.subscription_auth_fingerprint())

        prepared: Final = [await prepare(server) for server in allowed]
        targets: Final = tuple(item for item in prepared if isinstance(item, SubscriptionTarget))
        refusals: Final = [item for item in prepared if isinstance(item, MCPUpstreamAuthError)]
        if refusals and not targets:
            raise refusals[0]
        if refusals and not allow_partial_refusal:
            raise MCPError(code=-32602, message="Resource subscriptions require exactly one allowed server")
        return _SubscriptionTargets(targets, has_refusals=bool(refusals))


async def _resource_targets(context: OperationContext) -> tuple[SubscriptionTarget, ...]:
    return await _targets(context, allow_partial_refusal=False)


async def subscription_capabilities(context: OperationContext) -> tuple[frozenset[str], ServerCapabilities]:
    try:
        targets: Final = await _targets(context)
    except Exception:  # noqa: BLE001  # missing optional upstream credentials must not erase usable catalog results
        return frozenset(MCP_LEGACY_VERSIONS), ServerCapabilities()
    configured: Final = frozenset(target.server.protocol_version for target in targets)
    versions: Final = (
        configured | frozenset(MCP_LEGACY_VERSIONS) if not configured or "auto" in configured else configured
    )
    if not targets or any(
        target.server.protocol_version == "2026-07-28" and target.server.transport != "http" for target in targets
    ):
        return versions, ServerCapabilities()

    async def probe(target: SubscriptionTarget) -> ServerCapabilities:
        async def read(session: ClientSession) -> ServerCapabilities:
            return session.server_capabilities or ServerCapabilities()

        try:
            if await operations._mcp_server_rate_limit_rejection(target.server, context.user_api_key_auth) is not None:  # pyright: ignore[reportPrivateUsage]  # reuse request-scoped catalog admission
                return ServerCapabilities()
            with anyio.fail_after(MCP_TOOL_LISTING_TIMEOUT):
                return await target.client.run_with_session(read, quiet_on_error=True)
        except Exception:  # noqa: BLE001  # an optional notification probe must not disable an otherwise usable catalog
            return ServerCapabilities()

    declared: Final = tuple(await asyncio.gather(*(probe(target) for target in targets)))
    return versions, ServerCapabilities(
        tools=ToolsCapability(list_changed=True)
        if all(item.tools and item.tools.list_changed for item in declared)
        else None,
        prompts=PromptsCapability(list_changed=True)
        if all(item.prompts and item.prompts.list_changed for item in declared)
        else None,
        resources=ResourcesCapability(
            list_changed=all(item.resources and item.resources.list_changed for item in declared) or None,
            subscribe=(
                not (isinstance(targets, _SubscriptionTargets) and targets.has_refusals)
                and len(targets) == 1
                and any(item.resources and item.resources.subscribe for item in declared)
            )
            or None,
        )
        if any(item.resources for item in declared)
        else None,
    )


def _first_page(result: ListToolsResult) -> tuple[str, bool]:
    digest: Final = hashlib.sha256()
    for tool in result.tools:
        digest.update(tool.model_dump_json().encode())
    return digest.hexdigest(), result.next_cursor is not None


class StartupReply:
    def __init__(self) -> None:
        self.finished = asyncio.Event()
        self.page: tuple[str, bool] | None = None

    def record(self, result: ListToolsResult) -> None:
        if not self.finished.is_set():
            self.page = _first_page(result)

    def finish(self, *, sent: bool) -> None:
        if not sent:
            self.page = None
        self.finished.set()


class _Comparison:
    def __init__(self) -> None:
        self.first: tuple[str, bool] | None = None
        self.incomplete = False

    def observe(self, result: ListToolsResult | None) -> None:
        if result is not None and self.first is None:
            self.first = _first_page(result)
        if result is None or wire_page_has_failure(result):
            self.incomplete = True


async def _listing(
    event: ServerEvent, context: OperationContext, *, read_only: bool = False, comparison: _Comparison | None = None
) -> str | None:
    if isinstance(event, ResourceUpdated):
        return None
    operation: Final = (
        ListToolsRequest()
        if isinstance(event, ToolsListChanged)
        else ListPromptsRequest()
        if isinstance(event, PromptsListChanged)
        else ListResourcesRequest()
    )
    read: Final = replace(context, catalog_read=CatalogRead("digest")) if read_only else context
    gateway: Final = operations.GatewayOperations()
    digest: Final = hashlib.sha256()
    cursor: str | None = None  # rebind-ok: advance the signed gateway cursor for each catalog page
    with anyio.fail_after(MCP_TOOL_LISTING_TIMEOUT):
        for _ in range(MCP_TOOL_LISTING_MAX_PAGES):
            try:
                result = await gateway.execute(
                    operation.model_copy(update={"params": PaginatedRequestParams(cursor=cursor)}), read
                )
            except ToolListingFailedOutright:
                if comparison is not None:
                    comparison.observe(None)
                return digest.hexdigest()
            if comparison is not None and isinstance(result, ListToolsResult):
                comparison.observe(result)
            items = (
                result.tools
                if isinstance(result, ListToolsResult)
                else result.prompts
                if isinstance(result, ListPromptsResult)
                else result.resources
            )
            for item in items:
                digest.update(item.model_dump_json().encode())
            cursor = result.next_cursor
            if cursor is None:
                return digest.hexdigest()
    raise MCPError(code=-32603, message="Subscription catalog exceeds the pagination limit")


async def _enforce_rate_limit(context: OperationContext, server: MCPServer) -> None:
    await operations._enforce_mcp_server_rate_limit(context.user_api_key_auth, server)  # pyright: ignore[reportPrivateUsage]  # same admission policy as other gateway operations


async def _unmetered(_: OperationContext, __: MCPServer) -> None:
    return None


async def _admitted() -> ProxyRateLimitError | None:
    return None


@asynccontextmanager
async def _listener_admission(targets: tuple[SubscriptionTarget, ...]) -> AsyncGenerator[None]:
    scope: Final = operations._mcp_server_admission_memo.set(  # pyright: ignore[reportPrivateUsage]  # the listener's own catalog refreshes reuse its admission
        {target.server.server_id: asyncio.create_task(_admitted()) for target in targets}
    )
    try:
        yield
    finally:
        operations._mcp_server_admission_memo.reset(scope)  # pyright: ignore[reportPrivateUsage]  # restore the caller's admission scope


async def _recheck_authorization(check: Callable[[], Awaitable[OperationContext]]) -> None:
    while True:
        await asyncio.sleep(15)
        await check()


async def _deliver_legacy(
    ctx: ServerRequestContext,
    bus: _ListenerBus,
    check: Callable[[], Awaitable[OperationContext]],
    notifications: SubscriptionFilter,
    ready: Callable[[SubscriptionFilter], None] | None,
) -> NoReturn:
    events: Final = LegacyNotifications()
    unsubscribe: Final = bus.subscribe(events.publish)
    try:
        if ready is not None:
            ready(notifications)
        while True:
            event = await anext(events)
            await check()
            await ctx.session.send_notification(event_to_notification(event, {}))
    finally:
        unsubscribe()


def _validate_targets(targets: tuple[SubscriptionTarget, ...], requested: SubscriptionFilter) -> None:
    if any(target.server.protocol_version == "2026-07-28" and target.server.transport != "http" for target in targets):
        raise MCPError(code=-32602, message="Modern upstream subscriptions require HTTP")
    if not targets:
        raise HTTPException(status_code=403, detail="No authorized MCP subscription targets")
    if requested.resource_subscriptions and len(targets) != 1:
        raise MCPError(code=-32602, message="Resource subscriptions require exactly one allowed server")


async def _start_relays(
    group: TaskGroup,
    relay: Callable[..., Coroutine[object, object, None]],
    targets: tuple[SubscriptionTarget, ...],
    startup: "StartupCatalog | None",
) -> tuple[SubscriptionFilter, ...]:
    if startup is None:
        return tuple([SubscriptionFilter.model_validate(await group.start(relay, target)) for target in targets])

    pending: Final = iter(targets)
    active: Final = asyncio.Queue[SubscriptionFilter]()

    async def worker() -> None:
        for target in pending:
            try:
                if await target.client.subscription_auth_fingerprint() != target.credential:
                    raise MCPError(code=-32001, message="Subscription credential changed")
                active.put_nowait(SubscriptionFilter.model_validate(await group.start(relay, target)))
            except Exception:  # noqa: BLE001  # an optional connection failure cannot cancel other listeners
                verbose_logger.warning("Automatic MCP listener could not start")
                continue

    async with anyio.create_task_group() as workers:
        for _ in range(min(4, len(targets))):
            workers.start_soon(worker)
    if active.empty():
        raise MCPError(code=-32001, message="No automatic listener could start")
    return tuple(active.get_nowait() for _ in range(active.qsize()))


class StartupCatalog:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._views: Mapping[ServerEvent, str | None] = {}
        self._reply: StartupReply | None = None
        self._post: tuple[str, bool] | None = None
        self._uncertain = False
        self._armed = False
        self._reconciled = asyncio.Event()

    def begin_reply(self, reply: StartupReply | None = None) -> StartupReply | None:
        if self._armed or self._reply is not None:
            return None
        self._reply = reply or StartupReply()
        return self._reply

    async def announce(self, bus: _ListenerBus, changed: tuple[ServerEvent, ...]) -> None:
        await bus.ready.wait()
        for event in changed:
            if not isinstance(event, ToolsListChanged):
                await bus.publish(event)
        if self._reply is not None:
            await self._reply.finished.wait()
        page: Final = self._reply.page if self._reply is not None else None
        tools_changed: Final = (
            page != self._post if page is not None and self._post is not None else ToolsListChanged() in changed
        )
        if tools_changed or self._uncertain:
            await bus.publish(ToolsListChanged())
        self._reconciled.set()

    async def baseline(self, events: tuple[ServerEvent, ...], context: OperationContext) -> None:
        async with self._lock:
            for event in events:
                if event not in self._views:
                    await self._sample(event, context)

    async def _sample(
        self,
        event: ServerEvent,
        context: OperationContext,
        check: Callable[[], Awaitable[OperationContext]] | None = None,
    ) -> bool:
        sample: Final = _Comparison()
        view: Final = await _listing(event, context, read_only=True, comparison=sample)
        if sample.incomplete and check is not None:
            from secrets import randbelow

            await asyncio.sleep((50 + randbelow(100)) / 1000)
            retry: Final = _Comparison()
            retried: Final = await _listing(event, await check(), read_only=True, comparison=retry)
            return self._commit(event, retried, retry)
        return self._commit(event, view, sample)

    def _commit(self, event: ServerEvent, view: str | None, sample: _Comparison) -> bool:
        if isinstance(event, ToolsListChanged) and not self._armed and event in self._views:
            self._post = sample.first
            self._uncertain = sample.incomplete
        if sample.incomplete and event in self._views:
            return True
        changed: Final = event in self._views and self._views[event] != view
        self._views = {**self._views, event: view}
        return changed

    async def arm(
        self,
        targets: tuple[SubscriptionTarget, ...],
        events: tuple[ServerEvent, ...],
        check: Callable[[], Awaitable[OperationContext]],
    ) -> tuple[ServerEvent, ...]:
        context: Final = await check()
        for target in targets:
            operations.global_mcp_server_manager.invalidate_discovery_lists(target.server.server_id)
        changes: Final = tuple([event for event in events if await self._sample(event, context, check)])
        self._armed = True
        return changes

    async def forward(
        self,
        target: SubscriptionTarget,
        stream: AsyncIterable[ServerEvent],
        bus: _ListenerBus,
        check: Callable[[], Awaitable[OperationContext]],
    ) -> NoReturn:
        await self._reconciled.wait()
        async for event in stream:
            if await self.changed(target, event, check):
                await bus.publish(event)
        raise MCPError(code=-32001, message="Upstream subscription ended; listen again and refresh")

    async def changed(
        self, target: SubscriptionTarget, event: ServerEvent, check: Callable[[], Awaitable[OperationContext]]
    ) -> bool:
        async with self._lock:
            context: Final = await check()
            operations.global_mcp_server_manager.invalidate_discovery_lists(target.server.server_id)
            return await self._sample(event, context, check)


async def _relay_baseline(
    startup: StartupCatalog | None,
    events: tuple[ServerEvent, ...],
    supported: SubscriptionFilter,
    context: OperationContext,
) -> Mapping[ServerEvent, str | None]:
    if startup is None:
        return {event: await _listing(event, context) for event in events}
    await startup.baseline(_catalog_events(supported), context)
    return {}


def _catalog_events(notifications: SubscriptionFilter) -> tuple[ServerEvent, ...]:
    return tuple(
        event
        for event in (ToolsListChanged(), PromptsListChanged(), ResourcesListChanged())
        if event_matches(notifications, frozenset(), event)
    )


def _target_identity(targets: tuple[SubscriptionTarget, ...]) -> tuple[tuple[str, str], ...]:
    return tuple((configuration_identity(item.server), item.credential) for item in targets)


def _aggregate(context: OperationContext) -> bool:
    caller: Final = context.user_api_key_auth
    return (
        not context.mcp_proxy_mode
        and not context.mcp_servers
        and not getattr(getattr(caller, "object_permission", None), "mcp_tool_search_enabled", False)
    )


class _Initialization:
    def __init__(self) -> None:
        self.ready = asyncio.Event()
        self.selected = asyncio.Event()
        self.startup: StartupCatalog | None = None
        self.identity: tuple[tuple[str, str], ...] = ()

    def select(self, startup: StartupCatalog, targets: tuple[SubscriptionTarget, ...]) -> None:
        self.identity = _target_identity(targets)
        self.startup = startup
        self.selected.set()

    def finish(self) -> None:
        self.ready.set()
        self.selected.set()
        self.identity = ()
        self.startup = None


@dataclass
class LegacySubscriptionSession:
    group: TaskGroup
    authorization: SubscriptionAuthorization
    resources: Mapping[str, anyio.CancelScope]
    lock: asyncio.Lock


class GatewaySubscriptions:
    def __init__(
        self,
        *,
        max_listeners: int = 128,
        max_per_caller: int = 8,
        resolve_targets: Callable[[OperationContext], Awaitable[tuple[SubscriptionTarget, ...]]] = _targets,
    ) -> None:
        self._resolve_targets = resolve_targets
        self._slots = anyio.CapacityLimiter(max_listeners)
        self._upstream_slots = anyio.CapacityLimiter(max_listeners)
        self._max_per_caller = max_per_caller
        self._owners: tuple[str, ...] = ()
        self._legacy: Mapping[int, LegacySubscriptionSession] = {}
        self._legacy_started = asyncio.Event()
        self._initializing: Mapping[int, _Initialization] = {}

    async def listen(
        self,
        ctx: ServerRequestContext,
        params: SubscriptionsListenRequestParams,
        authorize: Callable[[], Awaitable[OperationContext]],
        owner: str,
    ) -> SubscriptionsListenResult:
        if ctx.protocol_version != "2026-07-28":
            raise MCPError(code=-32601, message="Subscriptions require the modern MCP protocol")
        async with self._capacity(owner):
            return await self._listen(ctx, params, authorize, _enforce_rate_limit)

    @asynccontextmanager
    async def _capacity(self, owner: str) -> AsyncGenerator[None]:
        if self._owners.count(owner) >= self._max_per_caller:
            raise MCPError(code=-32603, message="Caller subscription limit reached")
        try:
            self._slots.acquire_nowait()
        except anyio.WouldBlock as error:
            raise MCPError(code=-32603, message="Subscription limit reached") from error
        self._owners += (owner,)
        try:
            yield
        finally:
            position: Final = self._owners.index(owner)
            self._owners = self._owners[:position] + self._owners[position + 1 :]
            self._slots.release()

    @asynccontextmanager
    async def initializing(self, ctx: ServerRequestContext) -> AsyncGenerator[bool]:
        key: Final = id(ctx.session.client_params)
        if key in self._initializing:
            yield False
            return
        ready: Final = _Initialization()
        self._initializing = {**self._initializing, key: ready}
        try:
            yield True
        finally:
            ready.finish()
            self._initializing = {
                registered: event for registered, event in self._initializing.items() if registered != key
            }

    async def wait_initialized(self, ctx: ServerRequestContext) -> None:
        ready: Final = self._initializing.get(id(ctx.session.client_params))
        if ready is not None:
            await ready.ready.wait()

    async def first_page(
        self, ctx: ServerRequestContext, context: OperationContext, reply: StartupReply
    ) -> StartupReply | None:
        key: Final = id(ctx.session.client_params)
        state: Final = self._initializing.get(key)
        if state is None or state.ready.is_set():
            return None
        await state.selected.wait()
        session: Final = self._legacy.get(key)
        startup: Final = state.startup
        if startup is None or session is None:
            await state.ready.wait()
            return None
        if _aggregate(context) and session.authorization.matches(context):
            try:
                current: Final = await self._resolve_targets(context)
            except Exception:  # noqa: BLE001  # leave errors to the original list operation
                await state.ready.wait()
                return None
            if not state.ready.is_set() and state.identity == _target_identity(current):
                selected: Final = startup.begin_reply(reply)
                if selected is not None:
                    return selected
        await state.ready.wait()
        return None

    async def has_targets(self, authorization: SubscriptionAuthorization) -> bool:
        return bool(await self._resolve_targets(await authorization()))

    async def legacy_session(
        self, ctx: ServerRequestContext, authorization: SubscriptionAuthorization, startup: StartupCatalog | None = None
    ) -> None:
        key: Final = id(ctx.session.client_params)
        if ctx.session.client_params is None or key in self._legacy:
            return
        async with anyio.create_task_group() as group:
            state: Final = LegacySubscriptionSession(group, authorization, {}, asyncio.Lock())
            self._legacy = {**self._legacy, key: state}
            self._legacy_started.set()
            try:
                await group.start(
                    self._legacy_listener,
                    ctx,
                    SubscriptionFilter(tools_list_changed=True, prompts_list_changed=True, resources_list_changed=True),
                    authorization,
                    _unmetered,
                    None,
                    startup,
                )
                if (ready := self._initializing.get(key)) is not None:
                    ready.finish()
                await anyio.sleep_forever()
            finally:
                self._legacy = {registered: state for registered, state in self._legacy.items() if registered != key}
                group.cancel_scope.cancel()

    async def _legacy_listener(
        self,
        ctx: ServerRequestContext,
        notifications: SubscriptionFilter,
        authorization: SubscriptionAuthorization,
        admit: Callable[[OperationContext, MCPServer], Awaitable[None]],
        scope: anyio.CancelScope | None = None,
        startup: StartupCatalog | None = None,
        *,
        task_status: TaskStatus[None],
    ) -> None:
        with scope if scope is not None else anyio.CancelScope():

            def ready(honored: SubscriptionFilter) -> None:
                if (
                    notifications.resource_subscriptions
                    and honored.resource_subscriptions != notifications.resource_subscriptions
                ):
                    raise MCPError(code=-32602, message="Upstream does not support this resource subscription")
                task_status.started()

            async with self._capacity(authorization.owner):
                await self._listen(
                    ctx,
                    SubscriptionsListenRequestParams(notifications=notifications),
                    authorization,
                    admit,
                    ready,
                    startup,
                )

    async def legacy_resource(self, ctx: ServerRequestContext, uri: str, *, subscribe: bool) -> None:
        if ctx.session.client_params is None:
            raise MCPError(code=-32602, message="Resource subscriptions require a live legacy session")
        key: Final = id(ctx.session.client_params)
        with anyio.fail_after(10):
            while key not in self._legacy:
                self._legacy_started.clear()
                await self._legacy_started.wait()
        state: Final = self._legacy[key]
        async with state.lock:
            await state.authorization()
            if subscribe and uri not in state.resources:
                scope: Final = anyio.CancelScope()
                await state.group.start(
                    self._legacy_listener,
                    ctx,
                    SubscriptionFilter(resource_subscriptions=[uri]),
                    state.authorization,
                    _enforce_rate_limit,
                    scope,
                )
                state.resources = {**state.resources, uri: scope}
            elif not subscribe and uri in state.resources:
                state.resources[uri].cancel()
                state.resources = {resource: scope for resource, scope in state.resources.items() if resource != uri}

    async def _listen(
        self,
        ctx: ServerRequestContext,
        params: SubscriptionsListenRequestParams,
        authorize: Callable[[], Awaitable[OperationContext]],
        admit: Callable[[OperationContext, MCPServer], Awaitable[None]],
        ready: Callable[[SubscriptionFilter], None] | None = None,
        candidate: StartupCatalog | None = None,
    ) -> SubscriptionsListenResult:
        context: Final = await authorize()
        resolve: Final = (
            _resource_targets
            if params.notifications.resource_subscriptions and self._resolve_targets is _targets
            else self._resolve_targets
        )
        targets: Final = await resolve(context)
        _validate_targets(targets, params.notifications)
        startup: Final = candidate if candidate is not None and len(targets) > 1 and _aggregate(context) else None
        if startup is not None and (state := self._initializing.get(id(ctx.session.client_params))) is not None:
            state.select(startup, targets)
        bus: Final = _ListenerBus()
        handler: Final = ListenHandler(bus, max_subscriptions=1, max_buffered_events=128)

        async def check() -> OperationContext:
            fresh: Final = await authorize()
            current: Final = await resolve(fresh)
            if _target_identity(current) != _target_identity(targets):
                raise MCPError(code=-32001, message="Subscription authorization or upstream configuration changed")
            return fresh

        async def relay(target: SubscriptionTarget, *, task_status: TaskStatus[SubscriptionFilter]) -> None:
            await admit(context, target.server)

            legacy: Final = LegacyNotifications()

            async def connected(session: ClientSession) -> None:
                requested: Final = params.notifications
                supported: Final = _supported_notifications(
                    requested, session.server_capabilities or ServerCapabilities()
                )
                if ctx.protocol_version != "2026-07-28" and not any(supported.model_dump().values()):
                    task_status.started(SubscriptionFilter())
                    return
                requested_events: Final = _catalog_events(requested)
                baseline: Final = await _relay_baseline(startup, requested_events, supported, context)
                stream: Final = (
                    listen(
                        session,
                        tools_list_changed=bool(requested.tools_list_changed),
                        prompts_list_changed=bool(requested.prompts_list_changed),
                        resources_list_changed=bool(requested.resources_list_changed),
                        resource_subscriptions=requested.resource_subscriptions or (),
                    )
                    if session.protocol_version == "2026-07-28"
                    else legacy.listen(session, requested)
                )
                async with stream as subscription:
                    if startup is not None:
                        task_status.started(subscription.honored)
                        await startup.forward(target, subscription, bus, check)
                    events: Final = tuple(
                        event for event in requested_events if event_matches(subscription.honored, frozenset(), event)
                    )
                    setup_context: Final = await check()
                    catalog: Final = operations.global_mcp_server_manager
                    catalog.invalidate_discovery_lists(target.server.server_id)
                    catalog._drop_listed_tools(target.server.server_id)  # pyright: ignore[reportPrivateUsage]  # refresh the setup snapshot through the same catalog owner as event delivery
                    previous: Final = {event: await _listing(event, setup_context) for event in events}
                    setup_changes: Final = tuple(event for event in events if baseline[event] != previous[event])
                    task_status.started(subscription.honored)
                    await bus.ready.wait()
                    for event in setup_changes:
                        await bus.publish(event)
                    async for event in subscription:
                        fresh = await check()
                        manager = operations.global_mcp_server_manager
                        manager.invalidate_discovery_lists(target.server.server_id)
                        manager._drop_listed_tools(target.server.server_id)  # pyright: ignore[reportPrivateUsage]  # evict served catalogs without invalidating OAuth metadata
                        listing = await _listing(event, fresh)
                        if not isinstance(event, ResourceUpdated):
                            if previous.get(event) == listing:
                                continue
                            previous[event] = listing
                        await bus.publish(event)
                    raise MCPError(code=-32001, message="Upstream subscription ended; listen again and refresh")

            try:
                self._upstream_slots.acquire_nowait()
            except anyio.WouldBlock as error:
                raise MCPError(code=-32603, message="Upstream subscription limit reached") from error
            try:
                await target.client.run_with_session(connected, on_notification=legacy.receive)
            finally:
                self._upstream_slots.release()

        async with _listener_admission(targets), anyio.create_task_group() as group:
            honored: Final = await _start_relays(group, relay, targets, startup)
            notifications: Final = SubscriptionFilter(
                tools_list_changed=any(item.tools_list_changed for item in honored) or None,
                prompts_list_changed=any(item.prompts_list_changed for item in honored) or None,
                resources_list_changed=any(item.resources_list_changed for item in honored) or None,
                resource_subscriptions=list(
                    dict.fromkeys(chain.from_iterable(item.resource_subscriptions or () for item in honored))
                )
                or None,
            )
            if startup is not None:
                changed: Final = await startup.arm(targets, _catalog_events(notifications), check)

                group.start_soon(startup.announce, bus, changed)
            group.start_soon(_recheck_authorization, check)
            try:
                if ctx.protocol_version != "2026-07-28":
                    await _deliver_legacy(ctx, bus, check, notifications, ready)
                return await handler(
                    replace(ctx, session=_AuthorizedSession(ctx.session, check)),
                    params.model_copy(update={"notifications": notifications}),
                )
            finally:
                group.cancel_scope.cancel()

        raise MCPError(code=-32001, message="Subscription ended before completion")
