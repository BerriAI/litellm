"""
LiteLLM Proxy uses this MCP Client to connnect to other MCP servers.
"""

import asyncio
import base64
import hashlib
import inspect
import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Generator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, AbstractContextManager, AsyncExitStack, nullcontext, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.metadata import version
from itertools import count
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, TypeVar, cast, overload, runtime_checkable
from weakref import ReferenceType, WeakKeyDictionary
from weakref import ref as weakref_ref

import anyio
import httpx2
from httpx2._client import UseClientDefault
from httpx2._types import AuthTypes
from mcp import ClientSession, MCPError, ReadResourceResult, Resource, StdioServerParameters
from mcp.client._input_required import run_input_required_driver
from mcp.client.session import ClientRequestContext, ElicitationFnT, LoggingFnT, SamplingFnT
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import request_within_origin, stream_within_origin
from mcp.shared._stream_protocols import ReadStream, WriteStream
from mcp.shared.dispatcher import CallOptions
from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher
from mcp.shared.message import SessionMessage
from typing_extensions import ReadOnly, TypedDict, assert_never

_TransportStreams: TypeAlias = tuple[
    ReadStream[SessionMessage | Exception],
    WriteStream[SessionMessage],
]
_TransportContext: TypeAlias = AbstractAsyncContextManager[_TransportStreams]
_DispatcherFactory: TypeAlias = Callable[
    [ReadStream[SessionMessage | Exception], WriteStream[SessionMessage]], JSONRPCDispatcher
]
_SessionCallbackName: TypeAlias = Literal["sampling_callback", "elicitation_callback", "logging_callback"]
SESSION_CLEANUP_TIMEOUT_MESSAGE: Final = "MCP session cleanup timed out"


class _SessionCallbackMap(TypedDict):
    sampling_callback: ReadOnly[SamplingFnT | None]
    elicitation_callback: ReadOnly[ElicitationFnT | None]
    logging_callback: ReadOnly[LoggingFnT | None]
    response_hooks: ReadOnly[tuple[Callable[[httpx2.Response], Awaitable[None]], ...]]


from mcp.types import (
    CONNECTION_CLOSED,
    INTERNAL_ERROR,
    METHOD_NOT_FOUND,
    REQUEST_TIMEOUT,
    CacheableResult,
    ClientCapabilities,
    CreateMessageRequestParams,
    CreateMessageResult,
    CreateMessageResultWithTools,
    DiscoverResult,
    ElicitationCapability,
    ElicitRequestParams,
    ElicitResult,
    ErrorData,
    FormElicitationCapability,
    GetPromptRequestParams,
    GetPromptResult,
    Implementation,
    InitializedNotification,
    InitializeRequest,
    InitializeRequestParams,
    InitializeResult,
    InputRequiredResult,
    InputResponses,
    JSONRPCRequest,
    ListPromptsRequest,
    ListPromptsResult,
    ListResourcesRequest,
    ListResourcesResult,
    ListResourceTemplatesResult,
    ListToolsRequest,
    ListToolsResult,
    LoggingMessageNotificationParams,
    PaginatedRequestParams,
    Prompt,
    RequestId,
    ResourceTemplate,
    SamplingCapability,
    ServerNotification,
    UrlElicitationCapability,
)
from mcp.types import CallToolRequestParams as MCPCallToolRequestParams
from mcp.types import CallToolResult as MCPCallToolResult
from mcp.types import Tool as MCPTool
from pydantic import AnyUrl, TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.constants import (
    MCP_CLIENT_TIMEOUT,
    MCP_MAX_SSE_EVENT_SIZE_BYTES,
    MCP_NPM_CACHE_DIR,
    MCP_TOOL_LISTING_CURSOR_TTL_SECONDS,
    MCP_TOOL_LISTING_FINAL_PAGE_RETRY_WINDOW_SECONDS,
    MCP_TOOL_LISTING_MAX_PAGES,
    MCP_TOOL_LISTING_MAX_RETAINED_SESSIONS,
    MCP_TOOL_LISTING_MAX_RETAINED_SESSIONS_PER_OWNER,
    MCP_TOOL_LISTING_TIMEOUT,
)
from litellm.llms.custom_httpx.http_handler import get_ssl_configuration
from litellm.mcp_client.tools import list_tools_result_with_pagination, list_tools_with_pagination
from litellm.proxy.mcp_server.mcp_context import get_active_mcp_request_ctx
from litellm.proxy.mcp_server.mcp_debug import capture_upstream_error_response
from litellm.proxy.mcp_server.result_conversion import (
    age_freshness,
    aggregate_freshness,
    error_text_result,
    is_url_elicitation_required,
)
from litellm.types.llms.custom_http import VerifyTypes
from litellm.types.mcp import (
    MCP_LEGACY_VERSIONS,
    MCPAuth,
    MCPAuthType,
    MCPStdioConfig,
    MCPTransport,
    MCPTransportType,
    MCPUpstreamProtocol,
    credential_redirect_hook,
    has_header,
    validate_mcp_protocol_transport,
    without_header,
)

if TYPE_CHECKING:
    from litellm.proxy.mcp_server.contracts import CatalogListRequest, CatalogListResult
    from litellm.proxy.mcp_server.legacy_callbacks import ElicitationCallback


def _mcp_response_hooks() -> tuple[Callable[[httpx2.Response], Awaitable[None]], ...]:
    if get_active_mcp_request_ctx() is None:
        return (capture_upstream_error_response,)
    from litellm.proxy.mcp_server.legacy_callbacks import (
        get_scope_response,
        record_upstream_tool_authorization,
    )

    return (
        partial(record_upstream_tool_authorization, pending=get_scope_response()),
        capture_upstream_error_response,
    )


def to_basic_auth(auth_value: str) -> str:
    """Convert auth value to Basic Auth format."""
    return base64.b64encode(auth_value.encode("utf-8")).decode()


def strip_auth_scheme(auth_value: str, scheme: str) -> str:
    """Return ``auth_value`` with a leading ``<scheme>`` and separator removed, or unchanged when absent.

    Callers supply both a bare credential and a complete header value, so prefixing
    unconditionally yields ``Bearer Bearer <jwt>``. Scheme names are case-insensitive per
    RFC 7235. A credential is required after the scheme, so both a token that merely begins
    with the scheme text and a scheme with nothing behind it are returned untouched.
    Surrounding whitespace is left to ``_strip_header_whitespace`` at header-build time.
    """
    parts: Final = auth_value.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == scheme.lower():
        return parts[1]
    return auth_value


def to_basic_credentials(auth_value: str) -> str:
    """Return the base64 credentials for a ``Basic`` header, encoding only when needed.

    ``Basic <credentials>`` carries credentials that are already encoded, so encoding the whole
    value again would bury the scheme inside the payload. This has to run before
    :func:`to_basic_auth` rather than at header-build time, where no prefix is left to find.
    A schemed value whose remainder does not decode is the bare ``username:password`` shape with
    the scheme written in front of it, and is encoded rather than forwarded as an invalid header;
    a pair always contains ``:``, which is outside the base64 alphabet, so the two never collide.
    """
    credentials: Final = strip_auth_scheme(auth_value, "Basic")
    if credentials == auth_value:
        return to_basic_auth(auth_value)
    try:
        base64.b64decode(credentials, validate=True)
    except ValueError:
        return to_basic_auth(credentials)
    return credentials


def _strip_header_whitespace(headers: dict[str, str]) -> dict[str, str]:
    return {
        (key.strip() if isinstance(key, str) else key): (value.strip() if isinstance(value, str) else value)
        for key, value in headers.items()
    }


async def _receive_session_message(
    message: ServerNotification | Exception,
    *,
    stream_error: asyncio.Future[Exception],
    on_notification: Callable[[ServerNotification], Awaitable[None]] | None,
) -> None:
    if not isinstance(message, Exception):
        if on_notification is not None:
            await on_notification(message)
        return
    if not isinstance(message, (ValueError, httpx2.HTTPError, OSError)):
        return
    if not stream_error.done():
        stream_error.set_result(message)
    raise RuntimeError("MCP response stream failed")


def _first_non_cancelled_cause(exc: BaseException, cleanup_errors: tuple[Exception, ...] = ()) -> BaseException | None:
    queue: Final[list[BaseException]] = [exc]
    while queue:
        current = queue.pop(0)
        nested = getattr(current, "exceptions", None)
        if nested:
            queue.extend(nested)
        elif not isinstance(current, asyncio.CancelledError) and not any(current is error for error in cleanup_errors):
            return current
    return None


_SDK_READ_TIMEOUT_CODE: Final = REQUEST_TIMEOUT
"""The code the MCP SDK puts on its own elapsed read timeout."""
_RETRYABLE_DELETE_STATUSES: Final = frozenset({408, 429, 500, 502, 503, 504})


def as_mcp_read_timeout(exc: BaseException) -> TimeoutError | None:
    """Normalize an MCP SDK read timeout for client and gateway diagnostics, or return ``None``.

    The SDK reports its own elapsed read timeout as ``MCPError`` carrying ``REQUEST_TIMEOUT`` in a
    field that also carries relayed upstream JSON-RPC errors. The numeric code alone therefore
    cannot separate the two, and an upstream answering with the same application code would be
    reported as a gateway timeout it never caused. The SDK raises its own from inside an ``except TimeoutError``, so the elapsed timeout is
    on the context chain, while a relayed error is built from a received message and has no such
    chain; that is the discriminator.
    """
    if not isinstance(exc, MCPError) or exc.error.code != _SDK_READ_TIMEOUT_CODE:
        return None
    if not isinstance(exc.__context__, TimeoutError):
        return None
    return TimeoutError(exc.error.message)


TSessionResult = TypeVar("TSessionResult")
_ListPage = TypeVar("_ListPage", ListPromptsResult, ListResourcesResult, ListResourceTemplatesResult)
_ListItem = TypeVar("_ListItem")


class _ListingRetry(Protocol):
    def __call__(self, fetch: Callable[[], Awaitable[TSessionResult]], /) -> Awaitable[TSessionResult]: ...


async def _run_bounded_cleanup(operation: Callable[[], Awaitable[TSessionResult]], deadline: float) -> TSessionResult:
    async def run() -> TSessionResult:
        with anyio.fail_after(max(0, deadline - anyio.current_time()), shield=True):
            return await operation()

    # A cancelled asyncio.gather repeatedly forwards Task.cancel, bypassing AnyIO shields.
    # Isolate only cleanup, and drain it before propagating the caller's cancellation.
    task: Final = asyncio.create_task(run())
    interrupted: asyncio.CancelledError | None = None
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                interrupted = exc
            except Exception:
                break
        if interrupted is not None:
            if not task.cancelled():
                task.exception()
            raise interrupted
        return task.result()


class _MCPResponseStream(httpx2.AsyncByteStream):
    def __init__(self, stream: httpx2.AsyncByteStream, record_error: Callable[[Exception], None]) -> None:
        self._stream: Final = stream
        self._record_error: Final = record_error

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._stream:
                yield chunk
        except Exception as error:
            self._record_error(error)
            raise

    async def aclose(self) -> None:
        try:
            await self._stream.aclose()
        except Exception as error:
            self._record_error(error)
            raise


_ABANDONED_STDIO_SESSIONS: Final[set[asyncio.Task[object]]] = set()  # mutable-ok: keeps teardown tasks referenced


def _forget_abandoned_stdio_session(session: asyncio.Task[object]) -> None:
    _ABANDONED_STDIO_SESSIONS.discard(session)
    if not session.cancelled() and (error := session.exception()) is not None:
        verbose_logger.warning("MCP stdio session failed while closing after its caller was cancelled: %s", error)


async def _run_in_cancel_scope(scope: anyio.CancelScope, call: Awaitable[TSessionResult]) -> TSessionResult:
    with scope:
        return await call
    raise asyncio.CancelledError


async def _await_stdio_session(call: Awaitable[TSessionResult]) -> TSessionResult:
    """Run a stdio session in its own task, so a cancelled caller cannot interrupt the session's teardown.

    A caller awaited through asyncio.gather inside a cancelled AnyIO scope gets Task.cancel on every pass of
    the event loop, which keeps breaking the stdio teardown's shield and spins the loop. The session is
    cancelled once through its own scope instead. A caller cancelled once, like a timeout, still waits for the
    server process to close, and one cancelled again leaves the session closing in the background."""
    scope: Final = anyio.CancelScope()
    session: Final = asyncio.create_task(_run_in_cancel_scope(scope, call))
    try:
        return await asyncio.shield(session)
    except asyncio.CancelledError:
        if session.cancelled():
            return session.result()
        scope.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.wait((session,))
        if not session.done():
            _ABANDONED_STDIO_SESSIONS.add(session)
        session.add_done_callback(_forget_abandoned_stdio_session)
        raise


def _operation_trace_scope(transport: MCPTransport, *, queued: bool) -> AbstractContextManager[None]:
    if transport == MCPTransport.stdio:
        return nullcontext()
    try:
        from litellm.integrations.otel.plumbing.context import mcp_operation_trace_scope
    except ImportError:
        return nullcontext()
    return mcp_operation_trace_scope(queued=queued)


_SessionKey: TypeAlias = tuple[str, str]
_SessionTerminator: TypeAlias = Callable[[], Coroutine[object, object, None]]
_LISTING_SESSION_GENERATIONS: Final = count()


@dataclass(frozen=True)
class _RetainedListingSession:
    owner_key: _SessionKey
    terminate: _SessionTerminator
    timer: asyncio.TimerHandle | None
    pending_delay: float | None = None
    completed: bool = False
    page: int = 0
    generation: int = field(default_factory=lambda: next(_LISTING_SESSION_GENERATIONS), compare=False, repr=False)


class _ListingReleases:
    def __init__(self) -> None:
        self.check_closed: Callable[[], Awaitable[bool]] | None = None
        self.final_hold: _SessionTerminator | None = None
        self.page = 0
        self.completed = False
        self.outstanding = 0
        self.retry_delay = 0.0


class _ToolListingSessionTracker:
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        max_per_owner: int = MCP_TOOL_LISTING_MAX_RETAINED_SESSIONS_PER_OWNER,
        max_total: int = MCP_TOOL_LISTING_MAX_RETAINED_SESSIONS,
    ) -> None:
        self._loop_ref: Final[ReferenceType[asyncio.AbstractEventLoop]] = weakref_ref(loop)
        self.retry_owner: Final = f"worker:{os.urandom(16).hex()}"
        self._max_per_owner, self._max_total = max_per_owner, max_total
        self._entries: Final[dict[_SessionKey, _RetainedListingSession]] = {}  # mutable-ok: bounded LRU registry
        self._deferred: Final[dict[_SessionKey, _RetainedListingSession]] = {}  # mutable-ok: deferred timers
        self._retrying: Final[
            dict[_SessionKey, _RetainedListingSession]
        ] = {}  # mutable-ok: reserve capacity during DELETE
        self._expiring: Final[
            dict[_SessionKey, _RetainedListingSession]
        ] = {}  # mutable-ok: retained slots during cleanup
        self._releases: Final[dict[_SessionKey, _ListingReleases]] = {}  # mutable-ok: one group per retained session
        self.closing: Final[set[_SessionKey]] = set()  # mutable-ok: in-flight upstream DELETEs
        self._active_counts: Final[dict[_SessionKey, int]] = {}  # mutable-ok: tracks in-flight local continuations
        self._pending_cleanups: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: tracks deferred DELETE tasks

    def _active_loop(self) -> asyncio.AbstractEventLoop | None:
        loop: Final = self._loop_ref()
        return None if loop is None or loop.is_closed() else loop

    def _has_capacity(self, owner_key: _SessionKey, *, replacing: bool = False) -> bool:
        owner_count: Final = sum(1 for entry in self._entries.values() if entry.owner_key == owner_key)
        reserved: Final = sum(entry.owner_key == owner_key for entry in self._expiring.values())
        return owner_count + reserved < self._max_per_owner and (
            replacing or len(self._entries) + len(self._expiring) < self._max_total
        )

    def _pop_cancel(self, key: _SessionKey, *, deferred: bool = False) -> _RetainedListingSession | None:
        if (entry := (self._deferred if deferred else self._entries).pop(key, None)) and entry.timer is not None:
            entry.timer.cancel()
        return entry

    def _arm(self, key: _SessionKey, entry: _RetainedListingSession, delay: float, *, deferred: bool = False) -> None:
        if (loop := self._active_loop()) is not None:
            (self._deferred if deferred else self._entries)[key] = replace(
                entry, timer=loop.call_later(delay, self._on_expired, key, deferred), pending_delay=None
            )

    def _remaining_delay(self, entry: _RetainedListingSession, loop: asyncio.AbstractEventLoop | None) -> float | None:
        if entry.timer is not None:
            rem: Final = max(0.0, entry.timer.when() - loop.time()) if loop is not None else 0.0
            return rem if entry.pending_delay is None else min(entry.pending_delay, rem)
        return entry.pending_delay

    def _latest_reservation(self, key: _SessionKey) -> _RetainedListingSession | None:
        return max(
            filter(None, (self._expiring.get(key), self._retrying.get(key))),
            key=lambda candidate: (candidate.page, candidate.completed, candidate.generation),
            default=None,
        )

    def _latest_state(self, key: _SessionKey) -> _RetainedListingSession | None:
        return max(
            filter(None, (self._entries.get(key), self._deferred.get(key), self._latest_reservation(key))),
            key=lambda candidate: (candidate.page, candidate.completed, candidate.generation),
            default=None,
        )

    def try_retain(
        self,
        session_key: _SessionKey,
        owner_key: _SessionKey,
        delay_seconds: float,
        terminate: _SessionTerminator,
        *,
        preserve_delay: bool = False,
    ) -> bool:
        if (loop := self._active_loop()) is None:
            return False
        current: Final = self._entries.get(session_key)
        inherited: Final = current or self._deferred.get(session_key) or self._latest_reservation(session_key)
        if preserve_delay and inherited is not None and inherited.owner_key != owner_key:
            return False
        if (current is None or current.owner_key != owner_key) and not self._has_capacity(
            owner_key, replacing=current is not None
        ):
            return False
        existing, deferred = self._pop_cancel(session_key), self._pop_cancel(session_key, deferred=True)
        prior: Final = existing or deferred
        carried: Final = self._remaining_delay(prior, loop) if prior is not None else None
        delay: Final = carried if preserve_delay and carried is not None else max(0.0, delay_seconds)
        entry = _RetainedListingSession(owner_key, terminate, None, delay)  # rebind-ok: preserve failed retry state
        if preserve_delay and inherited is not None:
            entry = replace(  # rebind-ok: carry prior retry state
                entry, completed=inherited.completed, page=inherited.page
            )
        if self._active_counts.get(session_key, 0) > 0:
            self._entries[session_key] = entry
        else:
            self._arm(session_key, entry, delay)
        return True

    async def delete_if_idle(
        self,
        key: _SessionKey,
        delete: Callable[[], Awaitable[httpx2.Response]],
        on_active: Callable[[], None] | None = None,
    ) -> httpx2.Response | None:
        if on_active is not None and self.is_active(key):
            on_active()
            return None
        if self.is_retained_or_active(key) or key in self.closing:
            return None
        self.closing.add(key)
        try:
            return await delete()
        finally:
            self.closing.discard(key)

    def pause_expiration(self, session_key: _SessionKey, page: int = 0) -> None:
        if session_key in self.closing:
            raise MCPToolListingSessionExpired()
        previous: Final = self._releases.get(session_key)
        duplicate: Final = previous is not None and 0 < page <= previous.page
        if not self.is_active(session_key) and not duplicate:
            self._releases.pop(session_key, None)
        self._active_counts[session_key] = self._active_counts.get(session_key, 0) + 1
        loop: Final = self._active_loop()
        for store in (self._entries, self._deferred):
            if (existing := store.get(session_key)) is not None and existing.timer is not None:
                delay = self._remaining_delay(existing, loop)
                existing.timer.cancel()
                store[session_key] = replace(existing, timer=None, pending_delay=delay)

    def release_active(self, session_key: _SessionKey) -> None:
        if (remaining := self._active_counts.get(session_key, 0) - 1) > 0:
            self._active_counts[session_key] = remaining
            return
        self._active_counts.pop(session_key, None)
        for is_deferred, store in ((False, self._entries), (True, self._deferred)):
            if (existing := store.get(session_key)) is None or existing.pending_delay is None:
                continue
            if existing.timer is None or existing.timer.cancelled():
                self._on_expired(session_key, is_deferred) if existing.pending_delay <= 0 else self._arm(
                    session_key, existing, existing.pending_delay, deferred=is_deferred
                )

    def is_active(self, session_key: _SessionKey) -> bool:
        return self._active_counts.get(session_key, 0) > 0

    def is_retained_or_active(self, session_key: _SessionKey) -> bool:
        return (
            session_key in self._entries or session_key in self._deferred or self._active_counts.get(session_key, 0) > 0
        )

    def defer_if_absent(
        self,
        session_key: _SessionKey,
        owner_key: _SessionKey,
        delay_seconds: float,
        terminate: _SessionTerminator,
        *,
        completed: bool | None = None,
    ) -> bool:
        if self._active_loop() is None:
            return False
        delay, active = max(0.0, delay_seconds), self._active_counts.get(session_key, 0) > 0
        for is_deferred, store in ((False, self._entries), (True, self._deferred)):
            if (existing := store.get(session_key)) is not None:
                if active and existing.pending_delay is None:
                    store[session_key] = replace(existing, timer=None, pending_delay=delay)
                elif not active and (existing.timer is None or existing.timer.cancelled()):
                    self._arm(session_key, existing, delay, deferred=is_deferred)
                return True
        reservation: Final = self._latest_reservation(session_key)
        if reservation is not None and reservation.owner_key != owner_key:
            return False
        # DELETE retries inherit their reservation. A new continuation has its own page status.
        finished: Final = bool(reservation and reservation.completed) if completed is None else completed
        deferred: Final = self._can_defer(session_key, owner_key, finished)
        expiring: Final = self._expiring.get(session_key)
        if not deferred and (expiring is None or expiring.owner_key != owner_key):
            return False
        entry = _RetainedListingSession(  # rebind-ok: inherit cleanup page when one reserved this retry
            owner_key, terminate, None, delay if active else None, finished
        )
        if reservation is not None:
            entry = replace(entry, page=reservation.page)  # rebind-ok: carry cleanup page
        if active:
            pending: Final = self._deferred if deferred else self._entries
            pending[session_key] = entry
        else:
            self._arm(session_key, entry, delay, deferred=deferred)
        return True

    def _can_defer(self, key: _SessionKey, owner: _SessionKey, completed: bool) -> bool:
        current: Final = self._retrying.get(key)
        if current is not None and current.owner_key != owner:
            return False
        if current is None and len(self._deferred) + len(self._retrying) >= self._max_total:
            return False
        if completed:
            return True
        queued: Final = sum(entry.owner_key == owner and not entry.completed for entry in self._deferred.values())
        retrying: Final = sum(
            session != key and entry.owner_key == owner and not entry.completed
            for session, entry in self._retrying.items()
        )
        return queued + retrying < self._max_per_owner

    def defer_overflow(
        self,
        key: _SessionKey,
        owner: _SessionKey,
        delay: float,
        terminate: _SessionTerminator,
        renew: bool,
        *,
        completed: bool = False,
    ) -> bool:
        if (entry := self._entries.get(key)) is not None:
            return entry.owner_key == owner
        deferred: Final = self._deferred.get(key)
        if deferred is None:
            return self.defer_if_absent(key, owner, delay, terminate, completed=completed)
        if deferred.owner_key != owner or not renew:
            return deferred.owner_key == owner
        # Keep the original timer live until the replacement owns the slot.
        self._deferred.pop(key)
        if not self.defer_if_absent(key, owner, delay, terminate, completed=completed):
            self._deferred[key] = deferred
            return False
        if deferred.timer is not None:
            deferred.timer.cancel()
        return True

    def eviction_candidates(self, owner_key: _SessionKey) -> tuple[_SessionKey, ...]:
        owner_keys: Final = tuple(k for k, e in self._entries.items() if e.owner_key == owner_key)
        pool: Final = owner_keys if len(owner_keys) >= self._max_per_owner else self._entries
        if len(owner_keys) < self._max_per_owner and len(self._entries) < self._max_total:
            return ()
        return tuple(k for k in pool if self._active_counts.get(k, 0) == 0)

    def defer_completed(self, candidates: Sequence[_SessionKey], remote: frozenset[_SessionKey] = frozenset()) -> bool:
        for key in candidates:
            group: Final = self._releases.get(key)
            if group is None or not (group.completed or key in remote) or self.is_active(key):
                continue
            # The worker publishing completion owns the retry timer.
            if key in remote and not group.completed:
                self.discard(key)
                return True
            entry: Final = self._entries.get(key)
            # Completed pages share the bounded cleanup queue, without consuming
            # the per-owner allowance for unfinished listings.
            if entry is None or len(self._deferred) + len(self._retrying) >= self._max_total:
                continue
            delay: Final = self._remaining_delay(entry, self._active_loop())
            self._pop_cancel(key)
            self._arm(key, replace(entry, completed=True, page=group.page), delay or 0.0, deferred=True)
            return True
        return False

    async def reclaim_closed(self, candidates: Sequence[_SessionKey]) -> bool:
        # Upstream idle expiry can precede the proxy's cursor TTL.
        with anyio.move_on_after(1.0):
            for key in candidates:
                entry, group = self._entries.get(key), self._releases.get(key)
                if entry is None or self.is_active(key):
                    continue
                if group is None or group.check_closed is None:
                    continue
                if await group.check_closed() and self._entries.get(key) is entry and not self.is_active(key):
                    self.discard(key)
                    return True
        return False

    def release_callback(
        self,
        key: _SessionKey,
        page: int = 0,
        *,
        completed: bool = False,
        check_closed: Callable[[], Awaitable[bool]] | None = None,
        release_final_hold: _SessionTerminator | None = None,
    ) -> Callable[[float], None]:
        previous: Final = self._releases.get(key)
        # Older pages can still be in flight when a successor publishes its own deadline.
        if previous is None or page > previous.page:
            self._releases[key] = _ListingReleases()
        group: Final = self._releases[key]
        group.check_closed = check_closed
        group.page = max(group.page, page)
        group.completed = group.completed or (completed and page == group.page)
        if completed and release_final_hold is not None:
            group.final_hold = release_final_hold
        group.outstanding += 1
        released = False  # rebind-ok: each callback may release only once

        def abandon(delay: float) -> None:
            nonlocal released
            if released or self._releases.get(key) is not group:
                return
            released = True  # rebind-ok: ignore repeated cleanup of the same response
            group.outstanding -= 1
            group.retry_delay = max(group.retry_delay, delay)
            self.expire_if_abandoned(key)

        return abandon

    def expire_if_abandoned(self, key: _SessionKey) -> None:
        group: Final = self._releases.get(key)
        if group is not None and group.outstanding == 0 and not self.is_active(key):
            self.expire_in(key, group.retry_delay)

    def superseded(self, key: _SessionKey, page: int) -> bool:
        group: Final = self._releases.get(key)
        states: Final = (
            group,
            self._entries.get(key),
            self._deferred.get(key),
            self._retrying.get(key),
            self._expiring.get(key),
        )
        latest_page: Final = max((state.page for state in states if state), default=0)
        return 0 < page < latest_page

    def mark_unfinished(self, key: _SessionKey, owner_key: _SessionKey, page: int, owned: bool = True) -> None:
        if not owned:
            return
        authority: Final = self._latest_state(key)
        if authority is None or authority.owner_key != owner_key or authority.page > page:
            return
        if (group := self._releases.get(key)) is not None and group.page <= page:
            group.completed = False
        for reservations in (self._entries, self._deferred, self._retrying, self._expiring):
            if (entry := reservations.get(key)) is not None and entry.owner_key == owner_key and entry.page <= page:
                reservations[key] = replace(entry, completed=False)

    def has_retained_response(self, key: _SessionKey) -> bool:
        return key in self._releases

    def discard(self, session_key: _SessionKey) -> None:
        self._releases.pop(session_key, None)
        self._pop_cancel(session_key)
        self._pop_cancel(session_key, deferred=True)

    def expire_in(self, session_key: _SessionKey, delay_seconds: float) -> None:
        is_deferred: Final = session_key not in self._entries
        store: Final = self._deferred if is_deferred else self._entries
        if (existing := store.get(session_key)) is None:
            return
        if self._active_counts.get(session_key, 0) > 0:
            clamped: Final = max(0.0, delay_seconds)
            delay: Final = clamped if existing.pending_delay is None else min(existing.pending_delay, clamped)
            store[session_key] = replace(existing, timer=None, pending_delay=delay)
        elif delay_seconds <= 0:
            self._pop_cancel(session_key, deferred=is_deferred)
            self._terminate_expired(session_key, existing, is_deferred)
        elif (loop := self._active_loop()) is not None:
            if existing.timer is not None and not existing.timer.cancelled():
                if existing.timer.when() <= loop.time() + delay_seconds:
                    return
                existing.timer.cancel()
            self._arm(session_key, existing, delay_seconds, deferred=is_deferred)

    def _on_expired(self, session_key: _SessionKey, deferred: bool = False) -> None:
        store: Final = self._deferred if deferred else self._entries
        if self._active_counts.get(session_key, 0) == 0 and (entry := store.pop(session_key, None)) is not None:
            self._terminate_expired(session_key, entry, deferred)

    def _terminate_expired(self, key: _SessionKey, entry: _RetainedListingSession, deferred: bool) -> None:
        group: Final = self._releases.pop(key, None)
        # Completed walks can use the global cleanup queue. Keep the original
        # slot if the queue is full until DELETE or a retry takes ownership.
        completed: Final = entry.completed or (group is not None and group.completed)
        room: Final = len(self._deferred) + len(self._retrying) < self._max_total
        reservations: Final = self._retrying if deferred or (completed and room) else self._expiring
        reservation: Final = replace(entry, completed=completed, page=max(entry.page, group.page if group else 0))

        async def retry() -> None:
            try:
                await entry.terminate()
            finally:
                if (current := reservations.get(key)) is not None and current.generation == reservation.generation:
                    reservations.pop(key, None)

        reservations[key] = reservation
        self._spawn_termination(retry)

    def spawn_cleanup(self, work: _SessionTerminator) -> None:
        self._spawn_termination(work)

    async def _drain_final_page(self, key: _SessionKey, group: _ListingReleases, delay: float) -> None:
        await asyncio.sleep(delay)
        # Only relinquish this worker's completed retries. The usual close
        # reservation still checks other workers' holds and active requests.
        if group.final_hold:
            with anyio.move_on_after(1.0):
                await group.final_hold()
        if self._releases.get(key) is group and group.completed and not self.is_active(key):
            self.expire_in(key, 0.0)

    async def drain_cleanups(self, timeout: float) -> None:
        loop: Final = asyncio.get_running_loop()
        deadline: Final = loop.time() + timeout
        # Leave time for the lease check and upstream DELETE before the worker exits.
        delay: Final = max(0.0, timeout - 2.0)
        for key, group in self._releases.items():
            if not group.completed:
                continue
            entry: Final = self._entries.get(key) or self._deferred.get(key)
            if entry and entry.timer and entry.timer.when() > deadline - 2.0:
                self._spawn_termination(partial(self._drain_final_page, key, group, delay))
        # Let the normal expiry callbacks check remote leases. A different worker
        # may still be using a cursor that outlives this worker's shutdown budget.
        while loop.time() < deadline:
            if self._pending_cleanups:
                await asyncio.wait(tuple(self._pending_cleanups), timeout=max(0.0, deadline - loop.time()))
                continue
            entries = (*self._entries.values(), *self._deferred.values())
            due: Final = [
                entry.timer.when()
                for entry in entries
                if entry.timer is not None and not entry.timer.cancelled() and entry.timer.when() < deadline
            ]
            if not due:
                break
            await asyncio.sleep(max(0.0, min(due) - loop.time()))

    def _spawn_termination(self, terminate: _SessionTerminator) -> None:
        if (loop := self._active_loop()) is not None:
            task: Final = loop.create_task(terminate())
            self._pending_cleanups.add(task)
            task.add_done_callback(self._forget_cleanup)

    def _forget_cleanup(self, task: asyncio.Task[None]) -> None:
        self._pending_cleanups.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            verbose_logger.debug("Deferred MCP tool listing session cleanup failed: %s", error)


_LISTING_SESSION_TRACKERS: Final = WeakKeyDictionary[asyncio.AbstractEventLoop, _ToolListingSessionTracker]()


def _should_preserve_continuation_on_error(exc: BaseException) -> bool:
    if isinstance(exc, asyncio.CancelledError):
        return True
    if isinstance(exc, MCPToolListingSessionLimitError):
        return False
    if isinstance(exc, MCPError):
        return exc.code == INTERNAL_ERROR or as_mcp_read_timeout(exc) is not None
    if isinstance(exc, httpx2.HTTPStatusError):
        return exc.response.status_code != 404
    return True


def listing_session_tracker() -> _ToolListingSessionTracker:
    for stale in [k for k in list(_LISTING_SESSION_TRACKERS) if k.is_closed()]:
        _LISTING_SESSION_TRACKERS.pop(stale, None)
    return _LISTING_SESSION_TRACKERS.setdefault(loop := asyncio.get_running_loop(), _ToolListingSessionTracker(loop))


class MCPToolListingSessionError(MCPError):
    """A worker cannot safely return a page for this listing."""


class MCPToolListingSessionExpired(MCPToolListingSessionError):
    def __init__(self) -> None:
        super().__init__(code=-32602, message="Upstream session is closing or expired; start a fresh listing")


class MCPToolListingSessionLimitError(MCPToolListingSessionError):
    """Raised when a worker cannot admit another retained MCP tool listing session."""

    def __init__(self) -> None:
        super().__init__(code=INTERNAL_ERROR, message="Too many active MCP tool listing sessions")


@runtime_checkable
class _ListingRetries(Protocol):
    async def finish_retry(self, server_url: str, session_id: str, token: str, worker: str, delay: float) -> None: ...


@runtime_checkable
class _ListingCompletions(Protocol):
    async def mark_completed(self, key: _SessionKey, ttl: float) -> None: ...
    async def filter_completed(self, sessions: Sequence[_SessionKey]) -> frozenset[_SessionKey]: ...


@runtime_checkable
class _ListingCloseCoordinator(Protocol):
    async def reserve_close(self, server_url: str, session_id: str) -> float: ...


class ToolListingSessionLeaseCoordinator(Protocol):
    async def hold_active(self, server_url: str, session_id: str, token: str, hold_seconds: float) -> bool | None: ...
    async def release_active(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None: ...
    async def remaining_hold_seconds(self, server_url: str, session_id: str) -> float: ...
    async def mark_closed(self, server_url: str, session_id: str, ttl_seconds: float) -> None: ...
    async def filter_closed(self, sessions: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]: ...
    async def shorten_idle(self, server_url: str, session_id: str, token: str, idle_seconds: float) -> None:
        """Move the idle hold that `token`'s release wrote, unless a later release has replaced it."""
        ...


class ToolListingSession:
    def __init__(
        self,
        session_id: str | None = None,
        protocol_version: str | None = None,
        *,
        owner_scope: str = "",
        ttl_seconds: float = float(MCP_TOOL_LISTING_CURSOR_TTL_SECONDS),
        final_page_retry_window_seconds: float = MCP_TOOL_LISTING_FINAL_PAGE_RETRY_WINDOW_SECONDS,
        lease_coordinator: ToolListingSessionLeaseCoordinator | None = None,
        page: int = 0,
        aggregate: bool = False,
    ) -> None:
        self.session_id = session_id
        self.page = page
        self._aggregate = aggregate
        self._pending_retry_window: float | None = None
        self.protocol_version = protocol_version
        self.owner_scope = owner_scope
        self.ttl_seconds = max(0.0, ttl_seconds)
        self.final_page_retry_window_seconds = max(0.0, final_page_retry_window_seconds)
        self.lease_coordinator = lease_coordinator
        self.reattaching = session_id is not None
        self.upstream_gone = False
        self.lease_token: str | None = None
        self.initialized = False
        self.retention_seconds: float | None = None
        self.interrupted = False
        self.requires_retention = False
        self.preserve_delay = False
        self.retry: _ListingRetry | None = None
        self._release_retained: Callable[[float], None] | None = None
        self._reattached_key: _SessionKey | None = None
        self._abandoned_delay: float | None = None

    @property
    def headers(self) -> Mapping[str, str]:
        if self.session_id is None:
            return {}
        return {
            "Mcp-Session-Id": self.session_id,
            **({"MCP-Protocol-Version": self.protocol_version} if self.protocol_version is not None else {}),
        }

    def mark_initialized(self, protocol_version: str | None) -> None:
        self.protocol_version = protocol_version
        self.initialized = True

    def set_owner_scope(self, owner_scope: str) -> None:
        self.owner_scope = owner_scope

    def set_lease_token(self, token: str | None) -> None:
        self.lease_token = token

    def reject_reattachment(self) -> None:
        # Without a shared hold this attempt cannot own cleanup.
        self.session_id = None

    def set_release_retained(self, callback: Callable[[float], None]) -> None:
        self._release_retained = callback
        if self._abandoned_delay is not None:
            callback(self._abandoned_delay)

    def release_retained(self, delay_seconds: float = 0.0) -> None:
        prev: Final = self._abandoned_delay
        self._abandoned_delay = delay_seconds if prev is None else min(prev, delay_seconds)
        if self._release_retained is not None:
            self._release_retained(delay_seconds)

    def retain_for_page(self, *, had_cursor: bool, has_next_cursor: bool) -> None:
        self._pending_retry_window = None
        self.preserve_delay = False
        if has_next_cursor:
            self.retention_seconds = self.ttl_seconds if self.ttl_seconds > 0 else None
            self.requires_retention = self.retention_seconds is not None
            return
        self.requires_retention = False
        if had_cursor:
            window: Final = min(self.ttl_seconds, self.final_page_retry_window_seconds)
            self.retention_seconds = window if window > 0 else None
            if self._aggregate and window > 0:
                # Until every sibling finishes, the caller cannot retry this page.
                self._pending_retry_window = window
                self.retention_seconds = self.ttl_seconds
            return
        self.retention_seconds = None

    def pause_expiration(self, key: _SessionKey) -> None:
        listing_session_tracker().pause_expiration(key, self.page)
        self._reattached_key = key

    @staticmethod
    async def cursor_expired(
        sessions: Sequence["ToolListingSession | None"], coordinator: ToolListingSessionLeaseCoordinator | None
    ) -> bool:
        keys: Final = tuple(
            session._reattached_key
            for session in sessions
            if session is not None and session.requires_retention and session._reattached_key is not None
        )
        if not keys or coordinator is None:
            return any(not listing_session_tracker().is_retained_or_active(key) for key in keys)
        try:
            return bool(await asyncio.wait_for(coordinator.filter_closed(keys), 1.0))
        except Exception as error:
            raise MCPToolListingSessionError(
                code=INTERNAL_ERROR, message="Listing coordination unavailable; retry the same cursor"
            ) from error

    @property
    def pending_aggregate(self) -> bool:
        return self._pending_retry_window is not None

    def finish_aggregate_page(self) -> None:
        if self._pending_retry_window is not None:
            self.release_retained(self._pending_retry_window)
            self._pending_retry_window = None

    def stop_retaining(self, *, preserve_reattaching: bool = False) -> None:
        self._pending_retry_window = None
        self.requires_retention = False
        self.preserve_delay = preserve_reattaching and self.reattaching
        if not preserve_reattaching or not self.reattaching:
            self.retention_seconds = None
            return
        self.retention_seconds = self.ttl_seconds if self.ttl_seconds > 0 else None

    def stop_retaining_on_error(self, exc: BaseException) -> None:
        self.stop_retaining(preserve_reattaching=_should_preserve_continuation_on_error(exc))
        if isinstance(exc, asyncio.CancelledError) and self.reattaching and self.final_page_retry_window_seconds > 0:
            # No new cursor reached the caller. Only the interrupted attempt needs a retry window.
            self.interrupted = True
            self.retention_seconds = min(self.ttl_seconds, self.final_page_retry_window_seconds)

    async def observe_response(self, response: httpx2.Response) -> None:
        if self.reattaching and response.status_code in {404, 410} and response.request.method == "POST":
            self.upstream_gone = True
        if self.session_id is None and response.is_success:
            header_session_id: Final = response.headers.get("mcp-session-id")
            if header_session_id:
                self.session_id = header_session_id


class _MCPHTTPClient(httpx2.AsyncClient):
    cleanup_scope: anyio.CancelScope | None = None
    cleanup_errors: tuple[Exception, ...] = ()
    post_failure: asyncio.Future[Exception] | None = None
    listing_retry: _ListingRetry | None = None
    _listing_rate_limit: httpx2.HTTPStatusError | None = None

    async def run_listing_request(self, request: Callable[[], Awaitable[TSessionResult]]) -> TSessionResult:
        retry: Final = self.listing_retry
        if retry is None:
            return await request()

        async def attempt() -> TSessionResult:
            self._listing_rate_limit = None
            try:
                return await request()
            except MCPError as error:
                if self._listing_rate_limit is not None:
                    raise self._listing_rate_limit from error
                raise
            finally:
                self._listing_rate_limit = None

        return await retry(attempt)

    def _defer_listing_rate_limit(self, request: httpx2.Request, response: httpx2.Response) -> bool:
        if self.listing_retry is None or response.status_code != 429:
            return False
        try:
            message: Final = JSONRPCRequest.model_validate_json(request.content)
        except (ValidationError, httpx2.RequestNotRead):
            return False
        if message.method not in ("initialize", "server/discover", "tools/list"):
            return False
        # Let the SDK retire this request before retrying with a fresh JSON-RPC ID.
        self._listing_rate_limit = httpx2.HTTPStatusError(
            "Upstream MCP request rate limited", request=request, response=response
        )
        return True

    def _record_cleanup_error(self, error: Exception) -> None:
        if self.cleanup_scope is not None and self.cleanup_scope.shield:
            self.cleanup_errors += (error,)

    def _record_post_failure(self, request: httpx2.Request, error: Exception) -> None:
        if request.method != "POST":
            return
        if not isinstance(error, httpx2.HTTPStatusError):
            return
        if self.post_failure is None or self.post_failure.done():
            return
        self.post_failure.set_result(error)

    async def send(
        self,
        request: httpx2.Request,
        *,
        stream: bool = False,
        auth: AuthTypes | UseClientDefault | None = httpx2.USE_CLIENT_DEFAULT,
        follow_redirects: bool | UseClientDefault = httpx2.USE_CLIENT_DEFAULT,
    ) -> httpx2.Response:
        try:
            from litellm.integrations.otel.plumbing.context import mcp_trace_headers
        except ImportError:
            pass
        else:
            request.headers.update(mcp_trace_headers(request.headers))
        if request.method == "DELETE" and self.cleanup_scope is not None:

            async def terminate() -> httpx2.Response:
                termination: Final = await super(_MCPHTTPClient, self).send(
                    request, stream=stream, auth=auth, follow_redirects=follow_redirects
                )
                await termination.aread()
                return termination

            return await _run_bounded_cleanup(terminate, self.cleanup_scope.deadline)

        async def send_once() -> httpx2.Response:
            response: Final = await super(_MCPHTTPClient, self).send(
                request, stream=stream, auth=auth, follow_redirects=follow_redirects
            )
            failed_post: Final = request.method == "POST" and response.is_error and response.status_code != 404
            if failed_post and not self._defer_listing_rate_limit(request, response):
                await response.aclose()
                response.raise_for_status()
            if stream:
                response.stream = _MCPResponseStream(
                    cast(httpx2.AsyncByteStream, response.stream), self._record_cleanup_error
                )
            return response

        try:
            response: Final = (
                await self.listing_retry(send_once)
                if request.method == "POST" and self.listing_retry is not None
                else await send_once()
            )
            return response
        except Exception as error:
            self._record_post_failure(request, error)
            self._record_cleanup_error(error)
            raise


class MCPSigV4Auth(httpx2.Auth):
    """
    httpx2 Auth class that signs each request with AWS SigV4.
    This is used for MCP servers that require AWS SigV4 authentication,
    such as AWS Bedrock AgentCore MCP servers. httpx calls auth_flow()
    for every outgoing request, enabling per-request signature computation.
    """

    requires_request_body = True

    def __init__(
        self,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        aws_region_name: str | None = None,
        aws_service_name: str | None = None,
        aws_role_name: str | None = None,
        aws_session_name: str | None = None,
    ):
        try:
            from botocore.credentials import Credentials
        except ImportError:
            raise ImportError("Missing botocore to use AWS SigV4 authentication. Run 'pip install boto3'.")
        self.service_name = aws_service_name or "bedrock-agentcore"
        self.region_name = aws_region_name or "us-east-1"
        self.identity: Final[tuple[str, str, str | None, str | None]] = (
            self.service_name,
            self.region_name,
            aws_role_name,
            aws_access_key_id,
        )
        # Note: os.environ/ prefixed values are already resolved by
        # ProxyConfig._check_for_os_environ_vars() at config load time.
        # Values arrive here as plain strings.
        if aws_role_name:
            self.credentials = self._assume_role(
                aws_role_name=aws_role_name,
                aws_session_name=aws_session_name,
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                aws_session_token=aws_session_token,
                aws_region_name=self.region_name,
            )
        elif aws_access_key_id and aws_secret_access_key:
            self.credentials = Credentials(
                access_key=aws_access_key_id,
                secret_key=aws_secret_access_key,
                token=aws_session_token,
            )
        else:
            # Fall back to default boto3 credential chain
            import botocore.session

            session: Final = botocore.session.get_session()
            self.credentials = session.get_credentials()
            if self.credentials is None:
                raise ValueError(
                    "No AWS credentials found. Provide aws_access_key_id and "
                    "aws_secret_access_key, or configure default credentials "
                    "(env vars, ~/.aws/credentials, instance profile)."
                )

    @staticmethod
    def _assume_role(
        aws_role_name: str,
        aws_session_name: str | None,
        aws_access_key_id: str | None,
        aws_secret_access_key: str | None,
        aws_session_token: str | None,
        aws_region_name: str,
    ):
        """Call STS AssumeRole and return temporary credentials."""
        import time

        import boto3
        from botocore.credentials import RefreshableCredentials

        session_name: Final = aws_session_name or f"litellm-mcp-{int(time.time())}"
        sts_kwargs: Final[dict] = {"region_name": aws_region_name}
        if aws_access_key_id and aws_secret_access_key:
            sts_kwargs["aws_access_key_id"] = aws_access_key_id
            sts_kwargs["aws_secret_access_key"] = aws_secret_access_key
            if aws_session_token:
                sts_kwargs["aws_session_token"] = aws_session_token
        sts_client: Final = boto3.client("sts", **sts_kwargs)

        def assume() -> Mapping[str, str]:
            sts_creds: Final = sts_client.assume_role(
                RoleArn=aws_role_name,
                RoleSessionName=session_name,
            )["Credentials"]
            return MappingProxyType(
                {
                    "access_key": sts_creds["AccessKeyId"],
                    "secret_key": sts_creds["SecretAccessKey"],
                    "token": sts_creds["SessionToken"],
                    "expiry_time": sts_creds["Expiration"].isoformat(),
                }
            )

        return RefreshableCredentials.create_from_metadata(
            metadata=dict(assume()), refresh_using=assume, method="sts-assume-role"
        )

    def auth_flow(self, request: httpx2.Request) -> Generator[httpx2.Request, httpx2.Response, None]:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        # Build AWSRequest from the httpx Request.
        # Pass all request headers so the canonical SigV4 signature covers them.
        aws_request: Final = AWSRequest(
            method=request.method,
            url=str(request.url),
            data=request.content,
            headers=dict(request.headers),
        )
        # Sign the request — SigV4Auth.add_auth() adds Authorization,
        # X-Amz-Date, and X-Amz-Security-Token (if session token present).
        # Host header is derived automatically from the URL.
        sigv4: Final = SigV4Auth(self.credentials, self.service_name, self.region_name)
        sigv4.add_auth(aws_request)
        # Copy SigV4 headers back to the httpx request
        for header_name, header_value in aws_request.headers.items():
            request.headers[header_name] = header_value
        yield request


def _notify_stream_error(
    callback: Callable[[asyncio.Future[Exception]], None] | None,
    stream_error: asyncio.Future[Exception],
) -> None:
    if callback is not None:
        callback(stream_error)


def _notify_cleanup(callback: Callable[[], None] | None) -> None:
    if callback is not None:
        callback()


class _OwnerDiscoveryDispatcher(JSONRPCDispatcher):
    ttl_present: bool = False

    async def send_raw_request(
        self,
        method: str,
        params: Mapping[str, object] | None,
        opts: CallOptions | None = None,
        *,
        _related_request_id: RequestId | None = None,
    ) -> dict[str, object]:  # mutable-ok: the SDK dispatcher contract requires a dictionary result
        raw: Final = await super().send_raw_request(method, params, opts, _related_request_id=_related_request_id)
        if method == "resources/list":
            self.ttl_present = "ttlMs" in raw
        return raw


class _OwnerDiscovery:
    dispatcher: _OwnerDiscoveryDispatcher | None = None

    def create_dispatcher(
        self, read_stream: ReadStream[SessionMessage | Exception], write_stream: WriteStream[SessionMessage]
    ) -> _OwnerDiscoveryDispatcher:
        dispatcher: Final = _OwnerDiscoveryDispatcher(read_stream, write_stream)
        self.dispatcher = dispatcher
        return dispatcher


class _UnvalidatedClientSession(ClientSession):
    """Skips the SDK's output check, which lists the upstream's tools on a session with no schema cached."""

    async def validate_tool_result(self, name: str, result: MCPCallToolResult) -> None:
        return None


class MCPClient:
    """
    MCP Client supporting:
      SSE and HTTP transports
      Authentication via Bearer token, Basic Auth, or API Key
      Tool calling with error handling and result parsing
      Sampling callbacks for upstream server LLM requests
      Elicitation callbacks for upstream server user-input requests
    """

    def __init__(
        self,
        server_url: str = "",
        transport_type: MCPTransportType = MCPTransport.http,
        auth_type: MCPAuthType = None,
        auth_value: str | dict[str, str] | None = None,
        auth_header_name: str | None = None,
        timeout: float | None = None,
        stdio_config: MCPStdioConfig | None = None,
        extra_headers: dict[str, str] | None = None,
        ssl_verify: VerifyTypes | None = None,
        aws_auth: httpx2.Auth | None = None,
        resolved_auth: httpx2.Auth | None = None,
        sampling_callback: Callable | None = None,
        elicitation_callback: "ElicitationCallback | None" = None,
        logging_callback: LoggingFnT | None = None,
        protocol_version: MCPUpstreamProtocol = "auto",
        skip_tool_output_validation: bool = False,
        upstream_transport: httpx2.AsyncBaseTransport | None = None,
    ):
        self.protocol_version: MCPUpstreamProtocol = TypeAdapter[MCPUpstreamProtocol](
            MCPUpstreamProtocol
        ).validate_python(protocol_version)
        validate_mcp_protocol_transport(self.protocol_version, transport_type)
        # 2026-07-28 lists tools before every call, so its output check adds no list
        self.skip_tool_output_validation: Final = skip_tool_output_validation and self.protocol_version != "2026-07-28"
        self.server_url: str = server_url
        self.transport_type: MCPTransport = transport_type
        self.auth_type: MCPAuthType = auth_type
        self.timeout: float = timeout if timeout is not None else MCP_CLIENT_TIMEOUT
        self._mcp_auth_value: str | dict[str, str] | None = None
        # The one place this client decides which header its credential occupies: the operator's
        # configured slot on the v1 path, or the slot the v2 resolver's auth object already owns.
        # Every consumer reads this rather than re-deriving it, since each re-derivation so far
        # picked up a different bug.
        self._credential_slot: str | None = auth_header_name or getattr(resolved_auth, "header_name", None)
        self.stdio_config: MCPStdioConfig | None = stdio_config
        self.extra_headers: dict[str, str] | None = extra_headers
        self.ssl_verify: VerifyTypes | None = ssl_verify
        self._aws_auth: httpx2.Auth | None = aws_auth
        # A pre-resolved httpx2.Auth (e.g. from the v2 credential resolver) attached to the
        # upstream client's auth= slot, taking precedence over the SigV4 aws_auth.
        self._resolved_auth: httpx2.Auth | None = resolved_auth
        self._last_initialize_instructions: str | None = None
        self._sampling_callback: Callable | None = sampling_callback
        self._elicitation_callback: ElicitationCallback | None = elicitation_callback
        self._logging_callback: LoggingFnT | None = logging_callback
        self._upstream_transport: httpx2.AsyncBaseTransport | None = upstream_transport
        self._session_callbacks_override: _SessionCallbackMap | None = None
        # handle the basic auth value if provided
        if auth_value:
            self.update_auth_value(auth_value)

    def session_callbacks(self) -> _SessionCallbackMap:
        return {
            "sampling_callback": self._sampling_callback,
            "elicitation_callback": self._elicitation_callback,
            "logging_callback": self._logging_callback,
            "response_hooks": _mcp_response_hooks(),
        }

    def session_settings(self) -> tuple[MCPTransport, MCPUpstreamProtocol, float, bool, bool, bool, bool]:
        callbacks: Final = self.session_callbacks()
        return (
            self.transport_type,
            self.protocol_version,
            self.timeout,
            callbacks["sampling_callback"] is not None,
            callbacks["elicitation_callback"] is not None,
            callbacks["logging_callback"] is not None,
            self.skip_tool_output_validation,
        )

    def route_session_callbacks(self, callbacks: _SessionCallbackMap) -> None:
        self._session_callbacks_override = callbacks

    async def discovery_auth_fingerprint(self) -> str:
        return self._hash_discovery_auth(await self.prepare_request_auth(), self._aws_identity())

    async def subscription_auth_fingerprint(self) -> str:
        from litellm.proxy.mcp_server.outbound_credentials.client_credentials import (
            ClientCredentialsBearerAuth,
        )

        request: Final = await self.prepare_request_auth()
        auth: Final = self._resolved_auth
        if isinstance(auth, ClientCredentialsBearerAuth) and auth.subscription_identity is not None:
            request.headers[auth.header_name] = "managed-grant:" + auth.subscription_identity
        return self._hash_discovery_auth(request, self._aws_identity())

    def _aws_identity(self) -> tuple[str, str, str | None, str | None] | None:
        return self._aws_auth.identity if isinstance(self._aws_auth, MCPSigV4Auth) else None

    async def prepare_request_auth(self) -> httpx2.Request:
        """Preview the authenticated request without sending it, closing the auth flow afterwards."""
        request: Final = httpx2.Request(
            "POST", self.server_url or "http://localhost/", headers=self._get_auth_headers()
        )
        if self._resolved_auth is None:
            return request
        flow: Final = self._resolved_auth.async_auth_flow(request)
        try:
            authenticated: Final = await flow.__anext__()
            return authenticated
        finally:
            await flow.aclose()

    @staticmethod
    def _hash_discovery_auth(
        request: httpx2.Request, aws_identity: tuple[str, str, str | None, str | None] | None
    ) -> str:
        material: Final = json.dumps((str(request.url), tuple(sorted(request.headers.multi_items())), aws_identity))
        return hashlib.sha256(material.encode()).hexdigest()

    def _create_transport_context(
        self,
        listing_session: ToolListingSession | None = None,
    ) -> tuple[_TransportContext, httpx2.AsyncClient | None]:
        """
        Create the appropriate transport context based on transport type.
        Returns:
            Tuple of (transport_context, http_client).
            http_client is only set for HTTP transport and needs cleanup.
        """
        if self.transport_type == MCPTransport.stdio:
            if not self.stdio_config:
                raise ValueError("stdio_config is required for stdio transport")
            server_params: Final = StdioServerParameters(
                command=self.stdio_config.get("command", ""),
                args=self.stdio_config.get("args", []),
                env=self._get_safe_stdio_env(self.stdio_config.get("env")),
            )
            return stdio_client(server_params), None
        if self.transport_type == MCPTransport.sse:
            headers = self._get_auth_headers()
            httpx_client_factory = (
                self._create_httpx_client_factory()
                if self._upstream_transport is None
                else self._create_httpx_client_factory(transport=self._upstream_transport)
            )
            return (
                sse_client(
                    url=self.server_url,
                    timeout=self.timeout,
                    headers=headers,
                    httpx_client_factory=httpx_client_factory,
                ),
                None,
            )
        # HTTP transport (default)
        headers = self._get_auth_headers()
        httpx_client_factory = (
            self._create_httpx_client_factory(transport=self._upstream_transport, listing_session=listing_session)
            if listing_session is not None
            else self._create_httpx_client_factory()
            if self._upstream_transport is None
            else self._create_httpx_client_factory(transport=self._upstream_transport)
        )
        verbose_logger.debug("litellm headers for streamable_http_client: %s", headers)
        http_client: Final = httpx_client_factory(
            headers=headers | dict(listing_session.headers if listing_session is not None else {}),
            timeout=httpx2.Timeout(self.timeout),
        )
        transport_ctx: Final = streamable_http_client(
            url=self.server_url,
            http_client=http_client,
            terminate_on_close=listing_session is None,
            max_sse_event_size=MCP_MAX_SSE_EVENT_SIZE_BYTES,
        )
        return transport_ctx, http_client

    def _get_safe_stdio_env(self, provided_env: dict[str, str] | None) -> dict[str, str] | None:
        """
        Return a safe environment for the stdio subprocess.

        If provided_env is set, we use it as-is.
        If provided_env is None, we return a minimal allowlist from the parent environment
        to avoid leaking sensitive LiteLLM keys (OPENAI_API_KEY, etc.) to sub-processes.
        """
        if provided_env is not None:
            return provided_env

        # Minimal allowlist of safe/standard environment variables
        safe_keys: Final = {
            "PATH",
            "HOME",
            "USER",
            "LOGNAME",
            "TMPDIR",
            "TMP",
            "TEMP",
            "SHELL",
            "LANG",
            "LC_ALL",
            # Node/Package manager caches
            "NPM_CONFIG_CACHE",
            "PNPM_HOME",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            # System info
            "SYSTEMROOT",
            "COMSPEC",
            "PATHEXT",
            "WINDIR",
        }

        safe_env: Final[dict[str, str]] = {}
        for key in safe_keys:
            if key in os.environ:
                safe_env[key] = os.environ[key]

        if "NPM_CONFIG_CACHE" not in safe_env:
            safe_env["NPM_CONFIG_CACHE"] = MCP_NPM_CACHE_DIR

        return safe_env

    async def _prepare_session(self, session: ClientSession) -> InitializeResult | DiscoverResult:
        if self.protocol_version != "2026-07-28":
            return await self._initialize_session(session)
        discovery: Final = DiscoverResult.model_validate(await session.send_discover(self.protocol_version))
        if self.protocol_version not in discovery.supported_versions:
            raise MCPError(code=-32022, message="Upstream did not accept the configured MCP protocol version")
        session.adopt(discovery)
        if session.protocol_version != self.protocol_version:
            raise MCPError(code=-32022, message="Upstream selected an unsupported MCP protocol version")
        return discovery

    async def _initialize_session(self, session: ClientSession) -> InitializeResult:
        if self.protocol_version == "auto":
            automatic: Final = await session.initialize()
            if automatic.protocol_version not in MCP_LEGACY_VERSIONS:
                raise MCPError(code=-32022, message="Upstream selected an unsupported MCP protocol version")
            return automatic
        result: Final = await session.send_request(
            InitializeRequest(
                params=InitializeRequestParams(
                    protocol_version=self.protocol_version,
                    client_info=Implementation(name="litellm", version=version("litellm")),
                    capabilities=ClientCapabilities(
                        sampling=SamplingCapability() if self._sampling_callback is not None else None,
                        elicitation=ElicitationCapability(
                            form=FormElicitationCapability(), url=UrlElicitationCapability()
                        )
                        if self._elicitation_callback is not None
                        else None,
                    ),
                )
            ),
            InitializeResult,
        )
        if result.protocol_version != self.protocol_version:
            raise MCPError(code=-32022, message="Upstream did not accept the configured MCP protocol version")
        session.adopt(result)
        await session.send_notification(InitializedNotification())
        return result

    async def _execute_session_operation(
        self,
        transport_ctx: _TransportContext,
        operation: Callable[[ClientSession], Awaitable[TSessionResult]],
        http_client: httpx2.AsyncClient | None = None,
        *,
        on_stream_error: Callable[[asyncio.Future[Exception]], None] | None = None,
        on_cleanup: Callable[[], None] | None = None,
        on_notification: Callable[[ServerNotification], Awaitable[None]] | None = None,
        dispatcher_factory: _DispatcherFactory | None = None,
        listing_session: ToolListingSession | None = None,
    ) -> TSessionResult:
        """
        Execute an operation within a transport and session context.
        Handles entering/exiting contexts and running the operation.
        Passes sampling/elicitation/logging callbacks to the ClientSession
        so that upstream MCP servers can request LLM inference (sampling),
        user input (elicitation), or send log messages.
        """
        in_flight_error: BaseException | None = None
        with anyio.CancelScope() as cleanup_scope:
            if isinstance(http_client, _MCPHTTPClient):
                http_client.cleanup_scope = cleanup_scope
            try:
                transport: Final = await transport_ctx.__aenter__()
                try:
                    read_stream: Final = transport[0]
                    write_stream: Final = transport[1]
                    stream_error: Final[asyncio.Future[Exception]] = asyncio.get_running_loop().create_future()
                    if isinstance(http_client, _MCPHTTPClient):
                        http_client.post_failure = stream_error  # rebind-ok: operation-scoped stream error
                    _notify_stream_error(on_stream_error, stream_error)

                    session_kwargs: Final = (
                        self._session_callbacks_override
                        if self._session_callbacks_override is not None
                        else self.session_callbacks()
                    )
                    # The SDK drops a response stream that ends without a JSON-RPC reply, so nothing else
                    # ever fails the request.
                    session_type: Final = (
                        _UnvalidatedClientSession if self.skip_tool_output_validation else ClientSession
                    )
                    discovery_dispatcher: Final = (
                        dispatcher_factory(read_stream, write_stream) if dispatcher_factory is not None else None
                    )
                    session_ctx: Final = session_type(
                        read_stream if discovery_dispatcher is None else None,
                        write_stream if discovery_dispatcher is None else None,
                        dispatcher=discovery_dispatcher,
                        read_timeout_seconds=self.timeout,
                        message_handler=partial(
                            _receive_session_message, stream_error=stream_error, on_notification=on_notification
                        ),
                        sampling_callback=session_kwargs["sampling_callback"],
                        elicitation_callback=session_kwargs["elicitation_callback"],
                        logging_callback=session_kwargs["logging_callback"],
                    )
                    session: Final = await session_ctx.__aenter__()
                    try:
                        if listing_session is None or listing_session.session_id is None:
                            prepare: Final = partial(self._prepare_session, session)
                            init_result: Final = (
                                await http_client.run_listing_request(prepare)
                                if isinstance(http_client, _MCPHTTPClient)
                                else await prepare()
                            )
                            instructions: Final = getattr(init_result, "instructions", None)
                            self._last_initialize_instructions = (
                                instructions.strip() or None if isinstance(instructions, str) else None
                            )
                            if listing_session is not None:
                                listing_session.mark_initialized(session.protocol_version)
                        result: Final = (
                            await http_client.run_listing_request(partial(operation, session))
                            if isinstance(http_client, _MCPHTTPClient)
                            else await operation(session)
                        )
                    except BaseException as operation_error:
                        in_flight_error = operation_error
                        if isinstance(operation_error, MCPError) and stream_error.done():
                            raise stream_error.result()
                        raise
                    finally:
                        _notify_cleanup(on_cleanup)
                        cleanup_scope.shield = True
                        cleanup_scope.deadline = anyio.current_time() + 5
                        try:
                            await session_ctx.__aexit__(None, None, None)
                        except (Exception, asyncio.CancelledError) as e:
                            verbose_logger.debug("Error during session context exit: %s", e)
                            if in_flight_error is None and isinstance(e, asyncio.CancelledError):
                                raise
                except BaseException as e:
                    in_flight_error = e
                    raise
                finally:
                    _notify_cleanup(on_cleanup)
                    cleanup_scope.shield = True
                    cleanup_scope.deadline = min(cleanup_scope.deadline, anyio.current_time() + 5)
                    try:
                        await transport_ctx.__aexit__(None, None, None)
                    except (Exception, asyncio.CancelledError) as exit_error:
                        verbose_logger.debug("Error during transport context exit: %s", exit_error)
                        if in_flight_error is None and isinstance(exit_error, asyncio.CancelledError):
                            raise
                        root_cause: Final = _first_non_cancelled_cause(
                            exit_error, http_client.cleanup_errors if isinstance(http_client, _MCPHTTPClient) else ()
                        )
                        if root_cause is not None and isinstance(in_flight_error, asyncio.CancelledError):
                            raise root_cause from in_flight_error
            finally:
                cleanup_scope.shield = False
                if isinstance(http_client, _MCPHTTPClient):
                    http_client.cleanup_errors = ()
                    http_client.cleanup_scope = None
                    http_client.post_failure = None  # rebind-ok: clear operation-scoped stream error
        await anyio.lowlevel.checkpoint_if_cancelled()
        if cleanup_scope.cancel_called:
            raise (
                in_flight_error
                if in_flight_error is not None
                else asyncio.CancelledError(SESSION_CLEANUP_TIMEOUT_MESSAGE)
            )
        return result

    async def run_with_session(
        self,
        operation: Callable[[ClientSession], Awaitable[TSessionResult]],
        *,
        quiet_on_error: bool = False,
        on_stream_error: Callable[[asyncio.Future[Exception]], None] | None = None,
        on_cleanup: Callable[[], None] | None = None,
        on_notification: Callable[[ServerNotification], Awaitable[None]] | None = None,
        dispatcher_factory: _DispatcherFactory | None = None,
        listing_session: ToolListingSession | None = None,
    ) -> TSessionResult:
        """Open a session, run the provided coroutine, and clean up.

        quiet_on_error demotes the failure line to debug for callers that own the exception
        (call_tool / list_tools under raise_on_error), so an expected pass-through re-auth does
        not emit a warning per call; every other caller keeps the operator-visible warning."""
        http_client: httpx2.AsyncClient | None = None
        close_cancellation: asyncio.CancelledError | None = None
        capacity_error: MCPError | None = None
        in_flight_error: BaseException | None = None
        try:
            self._last_initialize_instructions = None
            transport_ctx, http_client = (  # rebind-ok: retain the created client for bounded cleanup
                self._create_transport_context(listing_session)
                if listing_session is not None
                else self._create_transport_context()
            )
            await self._pause_listing_session_expiration(http_client, listing_session)
            execution: Final = (
                self._execute_session_operation(
                    transport_ctx,
                    operation,
                    http_client=http_client,
                    on_stream_error=on_stream_error,
                    on_cleanup=on_cleanup,
                    on_notification=on_notification,
                    dispatcher_factory=dispatcher_factory,
                    listing_session=listing_session,
                )
                if (
                    on_stream_error is not None
                    or on_cleanup is not None
                    or on_notification is not None
                    or dispatcher_factory is not None
                    or listing_session is not None
                )
                else self._execute_session_operation(transport_ctx, operation, http_client=http_client)
            )
            with _operation_trace_scope(self.transport_type, queued=False):
                result: Final = await (
                    _await_stdio_session(execution) if self.transport_type == MCPTransport.stdio else execution
                )
        except Exception as e:
            in_flight_error = e  # rebind-ok: preserve the operation failure over cleanup cancellation
            if listing_session is not None:
                if listing_session.upstream_gone:
                    listing_session.stop_retaining()
                    raise MCPToolListingSessionExpired() from e
                listing_session.stop_retaining_on_error(e)
            read_timeout: Final = as_mcp_read_timeout(e)
            if read_timeout is not None:
                verbose_logger.warning(
                    "MCP client timed out after %ss waiting for a valid MCP response from %s",
                    self.timeout,
                    self.server_url or "stdio",
                )
                raise read_timeout from e
            _log: Final = verbose_logger.debug if quiet_on_error else verbose_logger.warning
            _log("MCP client run_with_session failed for %s", self.server_url or "stdio")
            raise
        except asyncio.CancelledError as e:
            in_flight_error = e  # rebind-ok: preserve the operation cancellation over cleanup cancellation
            if listing_session is not None:
                listing_session.stop_retaining_on_error(e)
            raise
        finally:
            if http_client is not None:
                try:
                    if (
                        listing_session is not None
                        and (err := await self._finalize_listing_session(http_client, listing_session)) is not None
                        and in_flight_error is None
                    ):
                        capacity_error = err  # rebind-ok: raise after closing client
                except (Exception, asyncio.CancelledError) as termination_error:  # noqa: BLE001  # cleanup failures must not replace the listing outcome
                    verbose_logger.debug("MCP tool listing session termination failed")
                    if isinstance(termination_error, asyncio.CancelledError) and in_flight_error is None:
                        close_cancellation = close_cancellation or termination_error
                try:
                    await _run_bounded_cleanup(http_client.aclose, anyio.current_time() + 1)
                except (Exception, asyncio.CancelledError) as e:
                    verbose_logger.debug("Error during http_client cleanup: %s", e)
                    if isinstance(e, asyncio.CancelledError) and in_flight_error is None:
                        close_cancellation = close_cancellation or e

        if close_cancellation is not None:
            raise close_cancellation
        if capacity_error is not None:
            raise capacity_error
        await anyio.lowlevel.checkpoint_if_cancelled()
        return result

    async def _pause_listing_session_expiration(
        self, http_client: httpx2.AsyncClient | None, listing_session: ToolListingSession | None
    ) -> bool:
        """Pause local expiration and acquire a distributed hold; returns True when local expiration was paused."""
        if http_client is None or listing_session is None or not listing_session.reattaching:
            return False
        if listing_session.session_id is None or not self.server_url:
            return False
        key: Final = (self.server_url, listing_session.session_id)
        tracker: Final = listing_session_tracker()
        listing_session.pause_expiration(key)
        coordinator: Final = listing_session.lease_coordinator
        if coordinator is None:
            return True
        token: Final = listing_session.lease_token or f"{listing_session.page}:{os.urandom(8).hex()}"
        hold: Final = partial(
            coordinator.hold_active,
            *key,
            token,
            max(self.timeout, MCP_TOOL_LISTING_TIMEOUT, listing_session.final_page_retry_window_seconds) + 5.0,
        )
        try:
            # Reuse the token if Redis applied the write but the reply was lost.
            with anyio.fail_after(2.0):
                for delay in (0.1, 0.2, 0.4, 0.8):
                    try:
                        acquired = await hold()
                        break
                    except Exception:  # noqa: BLE001  # retry transport failures within the shared deadline
                        await asyncio.sleep(delay)
                else:
                    acquired = await hold()
        except asyncio.CancelledError:
            listing_session.set_lease_token(token)
            raise
        except Exception as error:
            tracker.release_active(key)
            listing_session.reject_reattachment()
            raise MCPToolListingSessionError(
                code=INTERNAL_ERROR, message="Listing coordination unavailable; retry the same cursor"
            ) from error
        if acquired is False:
            tracker.release_active(key)
            listing_session.reject_reattachment()
            raise MCPToolListingSessionExpired()
        listing_session.set_lease_token(token)
        return True

    async def _release_listing_session_lease(self, listing_session: ToolListingSession, idle_seconds: float) -> None:
        """Release the distributed lease only; callers release local active state via listing_session_tracker()."""
        coordinator: Final = listing_session.lease_coordinator
        token: Final = listing_session.lease_token
        if coordinator is None or token is None:
            return
        if listing_session.session_id is None or not self.server_url:
            return
        try:
            await _run_bounded_cleanup(
                partial(coordinator.release_active, self.server_url, listing_session.session_id, token, idle_seconds),
                anyio.current_time() + 1.0,
            )
        except Exception:  # noqa: BLE001  # lease sync must not fail tool listing
            verbose_logger.debug("MCP tool listing session lease release failed")
        else:
            listing_session.set_lease_token(None)

    async def _remaining_listing_session_hold(
        self,
        lease_coordinator: ToolListingSessionLeaseCoordinator | None,
        session_id: str | None,
        *,
        bounded: bool = False,
    ) -> float | None:
        if lease_coordinator is None or session_id is None or not self.server_url:
            return 0.0
        try:
            operation: Final = (
                lease_coordinator.reserve_close
                if bounded and isinstance(lease_coordinator, _ListingCloseCoordinator)
                else lease_coordinator.remaining_hold_seconds
            )
            read: Final = partial(operation, self.server_url, session_id)
            value: Final = await _run_bounded_cleanup(read, anyio.current_time() + 1) if bounded else await read()
            return max(0.0, value)
        except Exception:  # noqa: BLE001  # lease read failure or timeout defers cleanup up to cursor TTL
            verbose_logger.debug("MCP tool listing session lease read failed")
            return None

    async def _mark_listing_session_closed(
        self, lease_coordinator: ToolListingSessionLeaseCoordinator | None, session_id: str | None, ttl_seconds: float
    ) -> None:
        if lease_coordinator is None or session_id is None or not self.server_url:
            return
        try:
            await asyncio.wait_for(lease_coordinator.mark_closed(self.server_url, session_id, ttl_seconds), 1.0)
        except Exception:  # noqa: BLE001  # lease sync must not fail cleanup
            verbose_logger.debug("MCP tool listing session close mark failed")

    async def _is_listing_session_closed(
        self, lease_coordinator: ToolListingSessionLeaseCoordinator | None, server_url: str, session_id: str | None
    ) -> bool:
        if lease_coordinator is None or session_id is None or not server_url:
            return False
        try:
            closed: Final = await asyncio.wait_for(lease_coordinator.filter_closed(((server_url, session_id),)), 1.0)
        except Exception:  # noqa: BLE001  # lease read failure falls back to local state
            verbose_logger.debug("MCP tool listing session close read failed")
            return False
        else:
            return (server_url, session_id) in closed

    async def _listing_session_gone(self, headers: Mapping[str, str]) -> bool:
        factory: Final = self._create_httpx_client_factory(transport=self._upstream_transport)
        try:
            async with (
                factory(headers=dict(headers), timeout=httpx2.Timeout(1.0)) as client,
                stream_within_origin(
                    client,
                    "POST",
                    self.server_url or "",
                    headers={"Accept": "application/json, text/event-stream"},
                    json={"jsonrpc": "2.0", "method": "ping", "id": uuid.uuid4().hex},
                ) as response,
            ):
                return response.status_code == 404
        except httpx2.HTTPError:
            return False

    async def _prune_closed_retained_sessions(
        self,
        tracker: _ToolListingSessionTracker,
        lease_coordinator: ToolListingSessionLeaseCoordinator | None,
        owner_key: tuple[str, str],
    ) -> bool:
        candidates: Final = tracker.eviction_candidates(owner_key)
        if tracker.defer_completed(candidates):
            return True
        if lease_coordinator is None:
            return await tracker.reclaim_closed(candidates)
        if not candidates:
            return False
        try:
            closed_keys: Final = await asyncio.wait_for(lease_coordinator.filter_closed(candidates), 1.0)
            if not closed_keys and isinstance(lease_coordinator, _ListingCompletions):
                completed: Final = await asyncio.wait_for(lease_coordinator.filter_completed(candidates), 1.0)
                if tracker.defer_completed(candidates, completed):
                    return True
        except Exception:  # noqa: BLE001  # bounded Redis check failure falls back to local cap
            verbose_logger.debug("MCP tool listing session bulk close check failed")
            return False
        for closed_key in closed_keys:
            tracker.discard(closed_key)
        return bool(closed_keys) or await tracker.reclaim_closed(candidates)

    async def _retain_listing_session_page(
        self,
        tracker: _ToolListingSessionTracker,
        listing_session: ToolListingSession,
        owner_key: _SessionKey,
        session_key: _SessionKey,
        retain: Callable[[], bool],
    ) -> tuple[bool, bool]:
        admitted: Final = retain()
        if admitted or not listing_session.requires_retention:
            return admitted, False
        pruned: Final = await self._prune_closed_retained_sessions(
            tracker, listing_session.lease_coordinator, owner_key
        )
        superseded: Final = listing_session.reattaching and tracker.superseded(session_key, listing_session.page)
        return not superseded and pruned and retain(), superseded

    async def _finish_listing_retention(
        self,
        http_client: httpx2.AsyncClient,
        tracker: _ToolListingSessionTracker,
        session_key: _SessionKey,
        listing_session: ToolListingSession,
        delay: float,
        admitted: bool,
        owned: bool,
        superseded: bool,
        retry_delete: Callable[[], bool],
    ) -> MCPError | None:
        if superseded:
            tracker.expire_if_abandoned(session_key)
            await self._release_listing_session_lease(listing_session, 0.0)
            return None
        if admitted or listing_session.reattaching:
            return await self._release_retained_page(tracker, session_key, listing_session, delay, owned)
        return await self._reject_listing_session(http_client, listing_session, retry_delete)

    @staticmethod
    def _defer_delay(remaining: float | None, budget: float, step: float) -> float:
        if remaining is None:
            return min(budget, step) if budget > 0 else 0.0
        if remaining <= 0:
            return 0.0
        return min(remaining, step) if step > 0 else remaining

    async def _shorten_listing_session_lease(
        self,
        shorten: Callable[[float], Awaitable[None]],
        delay_seconds: float,
        release: Callable[[float], None],
    ) -> None:
        try:
            await asyncio.wait_for(shorten(delay_seconds), 1.0)
        except Exception:  # noqa: BLE001  # fail-open: leave cursor-TTL expiry intact when Redis release fails
            return
        release(delay_seconds)

    async def _reject_listing_session(
        self, http_client: httpx2.AsyncClient, listing_session: ToolListingSession, retry_delete: Callable[[], bool]
    ) -> MCPError | None:
        try:
            await self._delete_listing_session_http(http_client, listing_session.headers, retry_delete)
        except Exception:  # noqa: BLE001  # cleanup failure must not mask capacity rejection
            verbose_logger.debug("MCP tool listing session termination failed")
        if not listing_session.requires_retention:
            return None
        if listing_session.lease_coordinator is None:
            verbose_logger.warning(
                "MCP tool listing session limit reached on this worker without coordination Redis. "
                "Multi-worker deployments need Redis for listing sessions, set general_settings.coordination_redis"
            )
        return MCPToolListingSessionLimitError()

    async def _release_retained_page(
        self,
        tracker: _ToolListingSessionTracker,
        session_key: _SessionKey,
        session: ToolListingSession,
        delay: float,
        owned: bool,
    ) -> MCPError | None:
        completed: Final = not session.requires_retention and not session.preserve_delay
        token: Final = session.lease_token
        coord: Final = session.lease_coordinator
        retry_owner: Final = tracker.retry_owner if completed and isinstance(coord, _ListingRetries) else token
        release: Final = (
            tracker.release_callback(
                session_key,
                session.page,
                completed=completed,
                release_final_hold=(
                    partial(coord.shorten_idle, *session_key, retry_owner, 0.0) if coord and retry_owner else None
                ),
                check_closed=partial(
                    self._listing_session_gone, dict(self._get_auth_headers()) | dict(session.headers)
                ),
            )
            if owned
            else None
        )
        if release is not None and session.interrupted:
            # A second cancellation may interrupt the Redis wait. Record this
            # attempt locally first, without shortening a successful peer's hold.
            release(delay)
        await self._release_listing_session_lease(session, delay)
        if release is None:
            return None if tracker.is_retained_or_active(session_key) else MCPToolListingSessionLimitError()
        if coord is None or token is None:
            session.set_release_retained(release)
        else:
            shorten: Final = (
                partial(coord.finish_retry, *session_key, token, tracker.retry_owner)
                if completed and isinstance(coord, _ListingRetries)
                else partial(coord.shorten_idle, *session_key, token)
            )
            session.set_release_retained(
                lambda seconds: tracker.spawn_cleanup(
                    partial(self._shorten_listing_session_lease, shorten, seconds, release)
                )
            )
            if completed and not session.pending_aggregate and isinstance(coord, _ListingRetries):
                await self._shorten_listing_session_lease(shorten, delay, release)
            if completed and isinstance(coord, _ListingCompletions):
                try:
                    # The originating worker may retain page one through several DELETE retries.
                    await asyncio.wait_for(coord.mark_completed(session_key, session.ttl_seconds), 1.0)
                except Exception:  # noqa: BLE001  # capacity hints must not fail a completed listing
                    verbose_logger.debug("MCP listing completion mark failed")
        return None

    async def _finalize_listing_session(
        self, http_client: httpx2.AsyncClient, listing_session: ToolListingSession
    ) -> MCPError | None:
        if listing_session.session_id is None or not self.server_url:
            return None
        tracker: Final = listing_session_tracker()
        session_key, reattach = (self.server_url, listing_session.session_id), listing_session.reattaching
        owner_key: Final = (listing_session.owner_scope, self.server_url)
        if session_key in tracker.closing:
            return None
        release_active: Final = partial(tracker.release_active, session_key) if reattach else int
        if tracker.superseded(session_key, listing_session.page) and reattach:
            release_active()
            tracker.expire_if_abandoned(session_key)
            await self._release_listing_session_lease(listing_session, 0.0)
            return None
        ttl: Final = max(0.0, listing_session.ttl_seconds)
        retry_step: Final = listing_session.final_page_retry_window_seconds or min(ttl, 5.0)
        terminator: Final = partial(
            self._terminate_listing_session,
            MappingProxyType(self._get_auth_headers()),
            MappingProxyType(dict(listing_session.headers)),
            listing_session.lease_coordinator,
            listing_session.session_id,
            owner_key,
            time.monotonic() + ttl + retry_step,
            retry_step,
        )
        defer: Final = partial(tracker.defer_if_absent, session_key, owner_key)
        retry_delete: Final = partial(defer, retry_step, terminator)
        if (delay := listing_session.retention_seconds) is not None and delay > 0:
            retain: Final = partial(
                tracker.try_retain,
                session_key,
                owner_key,
                delay,
                terminator,
                preserve_delay=listing_session.preserve_delay,
            )

            try:
                admitted, superseded_after_prune = await self._retain_listing_session_page(
                    tracker, listing_session, owner_key, session_key, retain
                )
                owned: Final = not superseded_after_prune and (
                    admitted
                    or (
                        reattach
                        and tracker.defer_overflow(
                            session_key,
                            owner_key,
                            delay,
                            terminator,
                            not listing_session.preserve_delay,
                            completed=not listing_session.requires_retention and not listing_session.preserve_delay,
                        )
                    )
                )
                tracker.mark_unfinished(
                    session_key,
                    owner_key,
                    listing_session.page,
                    owned and listing_session.requires_retention,
                )
            except asyncio.CancelledError:
                defer(delay if reattach else 0.0, terminator)
                raise
            finally:
                release_active()
            return await self._finish_listing_retention(
                http_client,
                tracker,
                session_key,
                listing_session,
                delay,
                admitted,
                owned,
                superseded_after_prune,
                retry_delete,
            )
        release_active()
        if reattach:
            tracker.expire_if_abandoned(session_key)
        try:
            await self._release_listing_session_lease(listing_session, 0.0)
            if tracker.is_active(session_key):
                return None
            if reattach:
                remaining: Final = await self._remaining_listing_session_hold(
                    listing_session.lease_coordinator, listing_session.session_id, bounded=True
                )
                if tracker.is_active(session_key) or tracker.has_retained_response(session_key):
                    return None
                if (defer_for := MCPClient._defer_delay(remaining, ttl, retry_step)) > 0:
                    defer(defer_for, terminator)
                    return None
        except asyncio.CancelledError:
            if not tracker.is_active(session_key):
                defer(retry_step or min(ttl, 5.0), terminator)
            raise
        tracker.discard(session_key)
        delete_response: Final = await self._delete_listing_session_http(
            http_client, listing_session.headers, retry_delete
        )
        if delete_response is not None and (
            delete_response.status_code < 300 or delete_response.status_code in {404, 410}
        ):
            await self._mark_listing_session_closed(listing_session.lease_coordinator, listing_session.session_id, ttl)
        return None

    async def _delete_listing_session_http(
        self,
        http_client: httpx2.AsyncClient,
        headers: Mapping[str, str],
        defer: Callable[[], bool] | None = None,
        *,
        on_active: Callable[[], None] | None = None,
    ) -> httpx2.Response | None:
        url: Final = self.server_url or ""
        session_id: Final = httpx2.Headers(headers)["mcp-session-id"]

        async def delete() -> httpx2.Response:
            # Schedule retries inside the shield, before caller cancellation can hide the response.
            try:
                response: Final = await request_within_origin(http_client, "DELETE", url, headers=headers)
            except (Exception, asyncio.CancelledError) as error:
                if defer is None or defer() or not isinstance(error, httpx2.TransportError):
                    raise
            else:
                if response.status_code not in _RETRYABLE_DELETE_STATUSES or defer is None or defer():
                    return response
            # Keep the close reservation and the original one-second deadline
            # for a single inline retry when the cleanup queue is full.
            await asyncio.sleep(0.1)
            return await request_within_origin(http_client, "DELETE", url, headers=headers)

        return await _run_bounded_cleanup(
            partial(listing_session_tracker().delete_if_idle, (url, session_id), delete, on_active),
            anyio.current_time() + 1,
        )

    async def _terminate_listing_session(
        self,
        auth_headers: Mapping[str, str],
        session_headers: Mapping[str, str],
        lease_coordinator: ToolListingSessionLeaseCoordinator | None = None,
        session_id: str | None = None,
        owner_key: tuple[str, str] | None = None,
        max_defer_deadline: float | None = None,
        retry_step: float = MCP_TOOL_LISTING_FINAL_PAGE_RETRY_WINDOW_SECONDS,
    ) -> None:
        server_url: Final = self.server_url
        if not server_url or await self._is_listing_session_closed(lease_coordinator, server_url, session_id):
            return
        deadline: Final = (
            max_defer_deadline
            if max_defer_deadline is not None
            else time.monotonic() + MCP_TOOL_LISTING_CURSOR_TTL_SECONDS
        )
        budget: Final = deadline - time.monotonic()
        step: Final = retry_step or min(budget, 5.0)

        def schedule_retry(delay: float, *, allow_zero: bool = False) -> None:
            if (delay < 0 if allow_zero else delay <= 0) or session_id is None:
                return
            retry_fn: Final = partial(
                self._terminate_listing_session,
                auth_headers,
                session_headers,
                lease_coordinator,
                session_id,
                owner_key,
                deadline,
                retry_step,
            )
            if not listing_session_tracker().defer_if_absent(
                (server_url, session_id), owner_key or ("", server_url), delay, retry_fn
            ):
                verbose_logger.warning("MCP listing cleanup could not reserve a retry slot")

        remaining: Final = await self._remaining_listing_session_hold(lease_coordinator, session_id, bounded=True)
        if session_id is not None and listing_session_tracker().is_retained_or_active((server_url, session_id)):
            if listing_session_tracker().is_active((server_url, session_id)):
                schedule_retry(0.0, allow_zero=True)
            return

        defer_for: Final = MCPClient._defer_delay(remaining, budget, step)
        if defer_for > 0:
            schedule_retry(defer_for)
            return
        factory: Final = self._create_httpx_client_factory(transport=self._upstream_transport)
        http_client: Final = factory(
            headers=dict(auth_headers) | dict(session_headers), timeout=httpx2.Timeout(self.timeout)
        )

        def schedule_delete_retry() -> None:
            retry_budget: Final = deadline - time.monotonic()
            schedule_retry(MCPClient._defer_delay(None, retry_budget, retry_step or min(retry_budget, 5.0)))

        try:
            delete_response: Final = await self._delete_listing_session_http(
                http_client, session_headers, on_active=partial(schedule_retry, 0.0, allow_zero=True)
            )
            if delete_response is None:
                return
            if delete_response.status_code < 300 or delete_response.status_code in {404, 410}:
                await self._mark_listing_session_closed(
                    lease_coordinator, session_id, MCP_TOOL_LISTING_CURSOR_TTL_SECONDS
                )
            elif delete_response.status_code in _RETRYABLE_DELETE_STATUSES:
                schedule_delete_retry()
        except Exception:  # noqa: BLE001  # background cleanup must not fail the event loop
            verbose_logger.debug("Deferred MCP tool listing session termination failed")
            schedule_delete_retry()
        finally:
            try:
                await _run_bounded_cleanup(http_client.aclose, anyio.current_time() + 1)
            except Exception:  # noqa: BLE001  # background cleanup must not fail the event loop
                verbose_logger.debug("Deferred MCP tool listing HTTP client cleanup failed")

    def open_persistent_session(
        self,
        admission: Callable[[], AbstractAsyncContextManager[None]] | None = None,
    ) -> "PersistentMCPSession":
        return PersistentMCPSession(self, admission)

    def update_auth_value(self, mcp_auth_value: str | dict[str, str]) -> None:
        """
        Set the authentication header for the MCP client.
        """
        if isinstance(mcp_auth_value, dict):
            self._mcp_auth_value = mcp_auth_value
        elif self.auth_type == MCPAuth.basic:
            self._mcp_auth_value = to_basic_credentials(mcp_auth_value)
        else:
            self._mcp_auth_value = mcp_auth_value

    def _header_slot(self, default: str) -> str:
        return self._credential_slot or default

    def _get_auth_headers(self) -> dict[str, str]:
        """Generate authentication headers based on auth type."""
        headers: Final[dict[str, str]] = {}
        if self._mcp_auth_value:
            if isinstance(self._mcp_auth_value, str):
                if self.auth_type == MCPAuth.bearer_token:
                    static_bearer: Final = strip_auth_scheme(self._mcp_auth_value, "Bearer")
                    headers[self._header_slot("Authorization")] = f"Bearer {static_bearer}"
                elif self.auth_type == MCPAuth.basic:
                    headers[self._header_slot("Authorization")] = f"Basic {self._mcp_auth_value}"
                elif self.auth_type == MCPAuth.api_key:
                    headers[self._header_slot("X-API-Key")] = self._mcp_auth_value
                elif self.auth_type == MCPAuth.authorization:
                    # This auth type means the caller owns the whole header value.
                    headers[self._header_slot("Authorization")] = self._mcp_auth_value
                elif self.auth_type == MCPAuth.oauth2:
                    oauth2_bearer: Final = strip_auth_scheme(self._mcp_auth_value, "Bearer")
                    headers[self._header_slot("Authorization")] = f"Bearer {oauth2_bearer}"
                elif self.auth_type == MCPAuth.token:
                    scheme_token: Final = strip_auth_scheme(self._mcp_auth_value, "token")
                    headers[self._header_slot("Authorization")] = f"token {scheme_token}"
                elif self.auth_type == MCPAuth.oauth2_token_exchange:
                    exchanged_bearer: Final = strip_auth_scheme(self._mcp_auth_value, "Bearer")
                    headers[self._header_slot("Authorization")] = f"Bearer {exchanged_bearer}"
            elif isinstance(self._mcp_auth_value, dict):
                headers.update(self._mcp_auth_value)
        # Note: aws_sigv4 auth is not handled here — SigV4 requires per-request
        # signing (including the body hash), so it uses httpx2.Auth flow instead
        # of static headers. See MCPSigV4Auth and _create_httpx_client_factory().
        # update the headers with the extra headers
        if self.extra_headers:
            # Mirrors _resolve_v2_auth: when the operator named a slot for the credential the
            # gateway resolved, no injected header may shadow it, case-insensitively, since HTTP
            # header names are. Without a configured slot the old precedence stands unchanged.
            slot: Final = self._credential_slot
            injected: Final = (
                without_header(self.extra_headers, slot) if slot and has_header(headers, slot) else self.extra_headers
            )
            headers.update(injected or {})
        return _strip_header_whitespace(headers)

    def _create_httpx_client_factory(
        self,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
        listing_session: ToolListingSession | None = None,
    ) -> Callable[..., httpx2.AsyncClient]:
        """
        Create a custom httpx2 client factory that uses LiteLLM's SSL configuration.
        This factory follows the same CA bundle path logic as http_handler.py:
        1. Check ssl_verify parameter (can be SSLContext, bool, or path to CA bundle)
        2. Check SSL_VERIFY environment variable
        3. Check SSL_CERT_FILE environment variable
        4. Fall back to certifi CA bundle
        """

        def factory(
            *,
            headers: dict[str, str] | None = None,
            timeout: httpx2.Timeout | None = None,
            auth: httpx2.Auth | None = None,
        ) -> httpx2.AsyncClient:
            """Create an httpx2.AsyncClient with LiteLLM's SSL configuration."""
            # Get unified SSL configuration using the same logic as http_handler.py
            ssl_config: Final = get_ssl_configuration(self.ssl_verify)
            verbose_logger.debug("MCP client using SSL configuration: %s", type(ssl_config).__name__)
            # The MCP SDK's sse_client and streamable_http_client call this factory without
            # passing auth=, so the fallback is used: a v2-resolved auth if present, else the
            # SigV4 aws_auth. Both are None for the common case — no behavior change.
            fallback_auth: Final = self._resolved_auth if self._resolved_auth is not None else self._aws_auth
            effective_auth: Final = auth if auth is not None else fallback_auth
            guard: Final = credential_redirect_hook(self.server_url, self._credential_slot)
            http_client: Final = _MCPHTTPClient(
                transport=transport,
                headers=headers,
                timeout=timeout,
                auth=effective_auth,
                verify=ssl_config,
                follow_redirects=True,
                event_hooks=MappingProxyType(
                    {
                        "response": list(
                            self._session_callbacks_override["response_hooks"]
                            if self._session_callbacks_override is not None
                            else _mcp_response_hooks()
                        )
                        + ([listing_session.observe_response] if listing_session is not None else []),
                        "request": [guard] if guard else [],
                    }
                ),
            )
            http_client.listing_retry = listing_session.retry if listing_session is not None else None
            return http_client

        return factory

    async def list_page(self, request: "CatalogListRequest") -> "CatalogListResult":
        from mcp.types import INVALID_PARAMS

        params: Final = request.params or PaginatedRequestParams()
        if isinstance(request, ListToolsRequest):
            return await self.list_tools_page(params)

        async def fetch(session: ClientSession) -> "CatalogListResult":
            capabilities: Final = session.server_capabilities
            empty: Final = (
                ListPromptsResult(prompts=[])
                if isinstance(request, ListPromptsRequest)
                else ListResourcesResult(resources=[])
                if isinstance(request, ListResourcesRequest)
                else ListResourceTemplatesResult(resource_templates=[])
            )
            supported: Final = capabilities is None or (
                capabilities.prompts is not None
                if isinstance(request, ListPromptsRequest)
                else capabilities.resources is not None
            )
            if not supported:
                if params.cursor is not None:
                    raise MCPError(
                        code=INVALID_PARAMS, message="Upstream catalog became unavailable; start a fresh listing"
                    )
                return empty
            try:
                if isinstance(request, ListPromptsRequest):
                    return await session.list_prompts(params=params)
                if isinstance(request, ListResourcesRequest):
                    return await session.list_resources(params=params)
                return await session.list_resource_templates(params=params)
            except MCPError as error:
                if error.error.code == METHOD_NOT_FOUND and params.cursor is None:
                    return empty
                raise

        with anyio.fail_after(max(self.timeout, MCP_TOOL_LISTING_TIMEOUT)):
            return await self.run_with_session(fetch, quiet_on_error=True)

    async def list_tools_page(
        self, params: PaginatedRequestParams, *, listing_session: ToolListingSession | None = None
    ) -> ListToolsResult:
        retained: Final = listing_session if self.transport_type == MCPTransport.http else None
        if retained is not None:
            retained.initialized = False
            retained.upstream_gone = False
            if params.cursor is None:
                retained.session_id = retained.protocol_version = retained.retention_seconds = None
            retained.reattaching = retained.session_id is not None

        async def fetch(session: ClientSession) -> ListToolsResult:
            # Reattached SDK sessions restart their request counter; IDs must remain unique upstream.
            result: Final = (
                ListToolsResult.model_validate(
                    await session._dispatcher.send_raw_request(  # pyright: ignore[reportPrivateUsage]  # SDK lacks request ID override
                        "tools/list",
                        params.model_dump(by_alias=True, mode="json", exclude_none=True),
                        {"request_id": uuid.uuid4().hex, "timeout": self.timeout},
                    )
                )
                if retained is not None and retained.session_id is not None and not retained.initialized
                else await session.list_tools(params=params)
            )
            if retained is not None:
                retained.retain_for_page(had_cursor=params.cursor is not None, has_next_cursor=bool(result.next_cursor))
            return result

        with anyio.fail_after(max(self.timeout, MCP_TOOL_LISTING_TIMEOUT)):
            if retained is None:
                return await self.run_with_session(fetch, quiet_on_error=True)
            return await self.run_with_session(fetch, quiet_on_error=True, listing_session=retained)

    async def list_tools(self, raise_on_error: bool = False) -> list[MCPTool]:
        return (await self.list_tools_result(raise_on_error=raise_on_error)).tools

    async def list_tools_result(self, raise_on_error: bool = False) -> ListToolsResult:
        """List available tools from the server.

        Args:
            raise_on_error: When True, re-raise exceptions instead of returning
                an empty list. Used by the proxy's pass-through MCP flow so it
                can surface upstream HTTP 401 responses as a proper 401 to the
                MCP client (triggering the upstream OAuth flow) rather than
                masking them as "connected, no tools".
        """
        verbose_logger.debug("MCP client listing tools from %s", self.server_url or "stdio")

        try:
            # A per-server timeout above the global default extends the whole-walk deadline
            listing_deadline: Final = max(self.timeout, MCP_TOOL_LISTING_TIMEOUT)
            listing: Final = await self.run_with_session(
                partial(
                    list_tools_result_with_pagination,
                    listing_deadline=listing_deadline,
                    require_complete=raise_on_error,
                ),
                quiet_on_error=raise_on_error,
            )
            tool_count: Final = len(listing.tools)
            tool_names: Final = tuple(tool.name for tool in listing.tools)
            verbose_logger.info(
                "MCP client listed %s tools from %s: %s", tool_count, self.server_url or "stdio", tool_names
            )
            return listing
        except asyncio.CancelledError:
            verbose_logger.warning("MCP client list_tools was cancelled")
            raise
        except Exception as e:
            error_type: Final = type(e).__name__
            # Mirror call_tool: when the caller opted into raise_on_error it owns the exception and
            # logs it at the fitting level (an expected pass-through re-auth 401 is info, not an
            # error), so log at debug here to avoid an error-level line + traceback that would trip
            # error-rate alerts on that expected signal. The swallow path still logs the full
            # exception because nothing downstream will surface the failure.
            _log: Final = verbose_logger.debug if raise_on_error else verbose_logger.exception
            _log(
                f"MCP client list_tools failed - "
                f"Error Type: {error_type}, "
                f"Error: {e}, "
                f"Server: {self.server_url or 'stdio'}, "
                f"Transport: {self.transport_type}"
            )
            # Check if it's a stream/connection error
            if "BrokenResourceError" in error_type or "Broken" in error_type:
                _log_broken: Final = verbose_logger.debug if raise_on_error else verbose_logger.error
                _log_broken(
                    "MCP client detected broken connection/stream during list_tools - "
                    "the MCP server may have crashed, disconnected, or timed out"
                )

            if raise_on_error:
                raise
            # Return empty list instead of raising to allow graceful degradation
            return ListToolsResult(tools=[])

    @staticmethod
    def error_tool_result(exc: Exception) -> MCPCallToolResult:
        """The error result ``call_tool`` returns when it swallows a failure (no re-execution)."""
        return error_text_result(exc)

    async def _request_with_interaction(
        self,
        session: ClientSession,
        request: Callable[[InputResponses | None, str | None], Awaitable[TSessionResult | InputRequiredResult]],
        input_responses: InputResponses | None,
        request_state: str | None,
        allow_input_required: bool,
    ) -> TSessionResult | InputRequiredResult:
        from litellm.proxy.mcp_server.contracts import ClientInteraction
        from litellm.proxy.mcp_server.interactions import LegacyClientInteraction, ModernClientInteraction

        with anyio.fail_after(self.timeout):
            first: Final = await request(input_responses, request_state)
            if allow_input_required:
                return await ModernClientInteraction(
                    session, allow_elicitation=self._elicitation_callback is not None
                ).complete(first, request)
            if not isinstance(first, InputRequiredResult):
                return first
            interaction: Final[ClientInteraction] = LegacyClientInteraction(session)
            return await run_input_required_driver(first, dispatch=interaction.request, retry=request)

    async def call_tool(
        self,
        call_tool_request_params: MCPCallToolRequestParams,
        host_progress_callback: Callable[..., Awaitable[None]] | None = None,
        raise_on_error: bool = False,
        allow_input_required: bool = False,
        persistent_session: "PersistentMCPSession | None" = None,
    ) -> MCPCallToolResult | InputRequiredResult:
        """
        Call an MCP Tool.

        persistent_session runs the call inside an already-open upstream session (one
        upstream mcp-session-id shared by every call of a stateful gateway session) instead of
        the per-call initialize + teardown that run_with_session performs.

        Args:
            raise_on_error: When True, re-raise the underlying exception instead of returning an
                ``isError=True`` result. The token-exchange (OBO) tool-call path uses this to detect
                an upstream 401 so it can re-mint the exchanged token and retry once; every other
                caller keeps the default and gets graceful ``isError`` degradation.
            allow_input_required: When True, a 2026-07-28 upstream may answer with an interim
                ``InputRequiredResult`` and it is returned as is. The SDK rejects it otherwise, so
                callers only opt in when the downstream side can carry it.
        """
        verbose_logger.info("MCP client calling tool '%s'", call_tool_request_params.name)

        async def on_progress(progress: float, total: float | None, message: str | None):
            percentage: Final = (progress / total * 100) if total else 0
            verbose_logger.info(
                f"MCP Tool '{call_tool_request_params.name}' progress: "
                f"{progress}/{total} ({percentage:.0f}%) - {message or ''}"
            )
            # Forward to Host if callback provided
            if host_progress_callback:
                try:
                    try:
                        inspect.signature(host_progress_callback).bind(progress, total, message)
                    except (TypeError, ValueError):
                        await host_progress_callback(progress, total)
                    else:
                        await host_progress_callback(progress, total, message)
                except Exception as e:
                    verbose_logger.warning("Failed to forward to Host: %s", e)

        async def _call_tool_operation(session: ClientSession):
            verbose_logger.debug("MCP client sending tool call to session")
            if self.protocol_version == "2026-07-28":
                tools: Final = await list_tools_with_pagination(
                    session, listing_deadline=max(self.timeout, MCP_TOOL_LISTING_TIMEOUT)
                )
                if not any(tool.name == call_tool_request_params.name for tool in tools):
                    raise MCPError(code=-32603, message="Tool schema is unavailable from the bounded upstream catalog")

            async def request(
                responses: InputResponses | None, state: str | None
            ) -> MCPCallToolResult | InputRequiredResult:
                return await session.call_tool(
                    name=call_tool_request_params.name,
                    arguments=call_tool_request_params.arguments,
                    input_responses=responses,
                    request_state=state,
                    progress_callback=on_progress,
                    allow_input_required=True,
                    meta=call_tool_request_params.meta or None,
                )

            return await self._request_with_interaction(
                session,
                request,
                call_tool_request_params.input_responses,
                call_tool_request_params.request_state,
                allow_input_required,
            )

        try:
            tool_result: Final = (
                await self.run_with_session(_call_tool_operation, quiet_on_error=raise_on_error)
                if persistent_session is None
                else await persistent_session.run(
                    _call_tool_operation,
                    quiet_on_error=raise_on_error,
                    callbacks=self.session_callbacks(),
                )
            )
            verbose_logger.info("MCP client tool call '%s' completed successfully", call_tool_request_params.name)
            return tool_result
        except asyncio.CancelledError:
            verbose_logger.warning("MCP client tool call timed out after %ss for %s", self.timeout, self.server_url)
            raise
        except Exception as e:
            import traceback

            error_trace: Final = traceback.format_exc()
            verbose_logger.debug("MCP client tool call traceback:\n%s", error_trace)
            # Log detailed error information
            error_type: Final = type(e).__name__
            if is_url_elicitation_required(e):
                raise
            # When the caller opted into raise_on_error it owns the exception and logs it at the
            # level that fits (an expected pass-through re-auth 401 is info, not an operator-actionable
            # error), so log at debug here to avoid an error-level line that would trip error-rate
            # alerts on that expected signal. The swallow path (raise_on_error=False) still logs at
            # error because nothing downstream will surface the failure.
            _log: Final = verbose_logger.debug if raise_on_error else verbose_logger.error
            _log(
                f"MCP client call_tool failed - "
                f"Error Type: {error_type}, "
                f"Error: {e}, "
                f"Tool: {call_tool_request_params.name}, "
                f"Server: {self.server_url or 'stdio'}, "
                f"Transport: {self.transport_type}"
            )
            # Check if it's a stream/connection error
            if "BrokenResourceError" in error_type or "Broken" in error_type:
                _log(
                    "MCP client detected broken connection/stream - "
                    "the MCP server may have crashed, disconnected, or timed out."
                )
            if raise_on_error:
                raise
            # Return a default error result instead of raising
            return self.error_tool_result(e)

    async def _run_optional_discovery(
        self,
        operation: Callable[[ClientSession], Awaitable[_ListPage]],
        *,
        dispatcher_factory: _DispatcherFactory | None = None,
    ) -> _ListPage:
        async def timed_operation(session: ClientSession) -> tuple[_ListPage, float]:
            result: Final = await operation(session)
            return result, time.monotonic()

        result, received = (
            await self.run_with_session(timed_operation)
            if dispatcher_factory is None
            else await self.run_with_session(timed_operation, dispatcher_factory=dispatcher_factory)
        )
        if dispatcher_factory is not None and "ttl_ms" not in result.model_fields_set:
            return result
        return age_freshness(result, time.monotonic() - received)

    async def _list_optional_pages(
        self,
        fetch_page: Callable[[PaginatedRequestParams | None], Awaitable[_ListPage]],
        items_of: Callable[[_ListPage], Sequence[_ListItem]],
        *,
        preserve_ttl_omission: bool = False,
    ) -> tuple[list[_ListItem], CacheableResult]:
        items: Final[list[_ListItem]] = []  # mutable-ok: bounded iterative page accumulation
        pages: Final[list[tuple[CacheableResult, float]]] = []  # mutable-ok: bounded pagination evidence
        cursors: Final[set[str]] = set()  # mutable-ok: constant-time detection of cursor cycles
        cursor: str | None = None  # rebind-ok: iterative traversal avoids recursion at the existing page cap
        with anyio.fail_after(max(self.timeout, MCP_TOOL_LISTING_TIMEOUT)):
            for page_index in range(MCP_TOOL_LISTING_MAX_PAGES):
                try:
                    page = await fetch_page(None if cursor is None else PaginatedRequestParams(cursor=cursor))
                except MCPError as error:
                    if page_index > 0 and error.error.code == METHOD_NOT_FOUND:
                        raise RuntimeError("MCP list operation became unavailable during pagination") from error
                    raise
                pages.append((page, time.monotonic()))
                items.extend(items_of(page))
                if not page.next_cursor:
                    break
                if page.next_cursor in cursors:
                    raise RuntimeError("MCP list pagination repeated a cursor")
                cursors.add(page.next_cursor)
                cursor = page.next_cursor
            else:
                raise RuntimeError(f"MCP list pagination exceeded {MCP_TOOL_LISTING_MAX_PAGES} pages")
            now: Final = time.monotonic()
            freshness: Final = aggregate_freshness(
                tuple(age_freshness(value, now - received) for value, received in pages)
            )
            if preserve_ttl_omission and all("ttl_ms" not in value.model_fields_set for value, _ in pages):
                return items, CacheableResult(cache_scope=freshness.cache_scope)
            return items, freshness

    async def list_prompts(self, *, raise_on_error: bool = False) -> list[Prompt]:
        return (await self.list_prompts_result(raise_on_error=raise_on_error)).prompts

    async def list_prompts_result(self, *, raise_on_error: bool = False) -> ListPromptsResult:
        """List available prompts from the server."""
        verbose_logger.debug("MCP client listing tools from %s", self.server_url or "stdio")

        async def _list_prompts_operation(session: ClientSession) -> ListPromptsResult:
            capabilities: Final = session.server_capabilities
            if capabilities is not None and capabilities.prompts is None:
                return ListPromptsResult(prompts=[])
            try:
                items, freshness = await self._list_optional_pages(
                    lambda params: session.list_prompts(params=params), lambda page: page.prompts
                )
                return ListPromptsResult(prompts=items, ttl_ms=freshness.ttl_ms, cache_scope=freshness.cache_scope)
            except MCPError as error:
                if error.error.code != METHOD_NOT_FOUND:
                    raise
                verbose_logger.debug(
                    "MCP client list_prompts is unsupported by %s: %s", self.server_url or "stdio", error
                )
                return ListPromptsResult(prompts=[])

        try:
            result: Final = await self._run_optional_discovery(_list_prompts_operation)
            prompt_count: Final = len(result.prompts)
            prompt_names: Final = [prompt.name for prompt in result.prompts]
            verbose_logger.info(
                "MCP client listed %s tools from %s: %s", prompt_count, self.server_url or "stdio", prompt_names
            )
            return result
        except asyncio.CancelledError:
            verbose_logger.warning("MCP client list_prompts was cancelled")
            raise
        except Exception as e:
            if raise_on_error:
                raise
            error_type: Final = type(e).__name__
            verbose_logger.error(
                "MCP client list_prompts failed - Error Type: %s, Error: %s, Server: %s, Transport: %s",
                error_type,
                e,
                self.server_url or "stdio",
                self.transport_type,
            )
            # Check if it's a stream/connection error
            if "BrokenResourceError" in error_type or "Broken" in error_type:
                verbose_logger.error(
                    "MCP client detected broken connection/stream during list_tools - "
                    "the MCP server may have crashed, disconnected, or timed out"
                )
            # Return empty list instead of raising to allow graceful degradation
            return ListPromptsResult(prompts=[])

    async def get_prompt(
        self, get_prompt_request_params: GetPromptRequestParams, *, allow_input_required: bool = False
    ) -> GetPromptResult | InputRequiredResult:
        """Fetch a prompt definition from the MCP server."""
        verbose_logger.info("MCP client fetching prompt '%s'", get_prompt_request_params.name)

        async def _get_prompt_operation(session: ClientSession):
            verbose_logger.debug("MCP client sending get_prompt request to session")

            async def request(
                responses: InputResponses | None, state: str | None
            ) -> GetPromptResult | InputRequiredResult:
                return await session.get_prompt(
                    name=get_prompt_request_params.name,
                    arguments=get_prompt_request_params.arguments,
                    input_responses=responses,
                    request_state=state,
                    allow_input_required=True,
                )

            return await self._request_with_interaction(
                session,
                request,
                get_prompt_request_params.input_responses,
                get_prompt_request_params.request_state,
                allow_input_required,
            )

        try:
            get_prompt_result: Final = await self.run_with_session(_get_prompt_operation)
            verbose_logger.info("MCP client get_prompt '%s' completed successfully", get_prompt_request_params.name)
            return get_prompt_result
        except asyncio.CancelledError:
            verbose_logger.warning("MCP client get_prompt was cancelled")
            raise
        except Exception as e:
            import traceback

            error_trace: Final = traceback.format_exc()
            verbose_logger.debug("MCP client get_prompt traceback:\n%s", error_trace)
            # Log detailed error information
            error_type: Final = type(e).__name__
            verbose_logger.error(
                "MCP client get_prompt failed - Error Type: %s, Error: %s, Prompt: %s, Server: %s, Transport: %s",
                error_type,
                e,
                get_prompt_request_params.name,
                self.server_url or "stdio",
                self.transport_type,
            )
            # Check if it's a stream/connection error
            if "BrokenResourceError" in error_type or "Broken" in error_type:
                verbose_logger.error(
                    "MCP client detected broken connection/stream during get_prompt - "
                    "the MCP server may have crashed, disconnected, or timed out."
                )
            raise

    async def list_resources(self, *, raise_on_error: bool = False) -> list[Resource]:
        return (await self.list_resources_result(raise_on_error=raise_on_error)).resources

    async def list_resources_result(
        self, *, raise_on_error: bool = False, for_owner_lookup: bool = False
    ) -> ListResourcesResult:
        """List available resources from the server."""
        verbose_logger.debug("MCP client listing resources from %s", self.server_url or "stdio")

        discovery: Final = _OwnerDiscovery() if for_owner_lookup else None

        async def _list_resources_operation(session: ClientSession) -> ListResourcesResult:
            capabilities: Final = session.server_capabilities
            empty: Final = (
                ListResourcesResult(resources=[], ttl_ms=0) if for_owner_lookup else ListResourcesResult(resources=[])
            )
            if capabilities is not None and capabilities.resources is None:
                return empty

            async def fetch_page(params: PaginatedRequestParams | None) -> ListResourcesResult:
                page: Final = await session.list_resources(params=params)
                dispatcher: Final = discovery.dispatcher if discovery is not None else None
                # Legacy sessions strip ttlMs before parsing. A stripped hint must not become a default TTL.
                if dispatcher is not None and dispatcher.ttl_present and "ttl_ms" not in page.model_fields_set:
                    return page.model_copy(update={"ttl_ms": 0})
                return page

            try:
                items, freshness = await self._list_optional_pages(
                    fetch_page, lambda page: page.resources, preserve_ttl_omission=for_owner_lookup
                )
                if "ttl_ms" not in freshness.model_fields_set:
                    return ListResourcesResult(resources=items, cache_scope=freshness.cache_scope)
                return ListResourcesResult(resources=items, ttl_ms=freshness.ttl_ms, cache_scope=freshness.cache_scope)
            except MCPError as error:
                if error.error.code != METHOD_NOT_FOUND:
                    raise
                verbose_logger.debug(
                    "MCP client list_resources is unsupported by %s: %s", self.server_url or "stdio", error
                )
                return empty

        try:
            result: Final = await self._run_optional_discovery(
                _list_resources_operation, dispatcher_factory=discovery.create_dispatcher if discovery else None
            )
            resource_count: Final = len(result.resources)
            resource_names: Final = [resource.name for resource in result.resources]
            verbose_logger.info(
                "MCP client listed %s resources from %s: %s", resource_count, self.server_url or "stdio", resource_names
            )
            return result
        except asyncio.CancelledError:
            verbose_logger.warning("MCP client list_resources was cancelled")
            raise
        except Exception as e:
            if raise_on_error:
                raise
            error_type: Final = type(e).__name__
            verbose_logger.error(
                "MCP client list_resources failed - Error Type: %s, Error: %s, Server: %s, Transport: %s",
                error_type,
                e,
                self.server_url or "stdio",
                self.transport_type,
            )
            # Check if it's a stream/connection error
            if "BrokenResourceError" in error_type or "Broken" in error_type:
                verbose_logger.error(
                    "MCP client detected broken connection/stream during list_resources - "
                    "the MCP server may have crashed, disconnected, or timed out"
                )
            # Return empty list instead of raising to allow graceful degradation
            return ListResourcesResult(resources=[])

    async def list_resource_templates(self, *, raise_on_error: bool = False) -> list[ResourceTemplate]:
        return (await self.list_resource_templates_result(raise_on_error=raise_on_error)).resource_templates

    async def list_resource_templates_result(self, *, raise_on_error: bool = False) -> ListResourceTemplatesResult:
        """List available resource templates from the server."""
        verbose_logger.debug("MCP client listing resource templates from %s", self.server_url or "stdio")

        async def _list_resource_templates_operation(session: ClientSession) -> ListResourceTemplatesResult:
            capabilities: Final = session.server_capabilities
            if capabilities is not None and capabilities.resources is None:
                return ListResourceTemplatesResult(resource_templates=[])
            try:
                items, freshness = await self._list_optional_pages(
                    lambda params: session.list_resource_templates(params=params), lambda page: page.resource_templates
                )
                return ListResourceTemplatesResult(
                    resource_templates=items, ttl_ms=freshness.ttl_ms, cache_scope=freshness.cache_scope
                )
            except MCPError as error:
                if error.error.code != METHOD_NOT_FOUND:
                    raise
                verbose_logger.debug(
                    "MCP client list_resource_templates is unsupported by %s: %s", self.server_url or "stdio", error
                )
                return ListResourceTemplatesResult(resource_templates=[])

        try:
            result: Final = await self._run_optional_discovery(_list_resource_templates_operation)
            resource_template_count: Final = len(result.resource_templates)
            resource_template_names: Final = [resource_template.name for resource_template in result.resource_templates]
            verbose_logger.info(
                "MCP client listed %s resource templates from %s: %s",
                resource_template_count,
                self.server_url or "stdio",
                resource_template_names,
            )
            return result
        except asyncio.CancelledError:
            verbose_logger.warning("MCP client list_resource_templates was cancelled")
            raise
        except Exception as e:
            if raise_on_error:
                raise
            error_type: Final = type(e).__name__
            verbose_logger.error(
                "MCP client list_resource_templates failed - Error Type: %s, Error: %s, Server: %s, Transport: %s",
                error_type,
                e,
                self.server_url or "stdio",
                self.transport_type,
            )
            # Check if it's a stream/connection error
            if "BrokenResourceError" in error_type or "Broken" in error_type:
                verbose_logger.error(
                    "MCP client detected broken connection/stream during list_resource_templates - "
                    "the MCP server may have crashed, disconnected, or timed out"
                )
            # Return empty list instead of raising to allow graceful degradation
            return ListResourceTemplatesResult(resource_templates=[])

    async def read_resource(
        self,
        url: AnyUrl | str,
        *,
        input_responses: InputResponses | None = None,
        request_state: str | None = None,
        allow_input_required: bool = False,
    ) -> ReadResourceResult | InputRequiredResult:
        """Fetch resource contents from the MCP server."""
        verbose_logger.info("MCP client fetching resource '%s'", url)

        async def _read_resource_operation(session: ClientSession):
            verbose_logger.debug("MCP client sending read_resource request to session")

            async def request(
                responses: InputResponses | None, state: str | None
            ) -> ReadResourceResult | InputRequiredResult:
                return await session.read_resource(
                    str(url),
                    input_responses=responses,
                    request_state=state,
                    allow_input_required=True,
                )

            return await self._request_with_interaction(
                session,
                request,
                input_responses,
                request_state,
                allow_input_required,
            )

        try:
            read_resource_result: Final = await self.run_with_session(_read_resource_operation)
            verbose_logger.info("MCP client read_resource '%s' completed successfully", url)
            return read_resource_result
        except asyncio.CancelledError:
            verbose_logger.warning("MCP client read_resource was cancelled")
            raise
        except Exception as e:
            import traceback

            error_trace: Final = traceback.format_exc()
            verbose_logger.debug("MCP client read_resource traceback:\n%s", error_trace)
            # Log detailed error information
            error_type: Final = type(e).__name__
            verbose_logger.error(
                "MCP client read_resource failed - Error Type: %s, Error: %s, Url: %s, Server: %s, Transport: %s",
                error_type,
                e,
                url,
                self.server_url or "stdio",
                self.transport_type,
            )
            # Check if it's a stream/connection error
            if "BrokenResourceError" in error_type or "Broken" in error_type:
                verbose_logger.error(
                    "MCP client detected broken connection/stream during read_resource - "
                    "the MCP server may have crashed, disconnected, or timed out."
                )
            raise


_PendingOperation: TypeAlias = tuple[
    Callable[[ClientSession], Awaitable[object]],
    asyncio.Future[object],
    _SessionCallbackMap | None,
]
_MAX_PENDING_OPERATIONS: Final = 64


def _ends_session(outcome: BaseException) -> bool:
    if isinstance(
        outcome,
        (httpx2.HTTPError, OSError, anyio.BrokenResourceError, anyio.ClosedResourceError, anyio.EndOfStream),
    ):
        return True
    return isinstance(outcome, MCPError) and outcome.error.code == CONNECTION_CLOSED


def _deliver_persistent_outcome(
    future: asyncio.Future[object],
    outcome: object,
    stream_error: asyncio.Future[Exception] | None,
) -> bool:
    mapped_outcome: Final = (
        stream_error.result()
        if isinstance(outcome, MCPError) and stream_error is not None and stream_error.done()
        else outcome
    )
    if not future.done():
        if isinstance(mapped_outcome, Exception):
            future.set_exception(mapped_outcome)
        elif isinstance(mapped_outcome, BaseException):
            future.set_exception(RuntimeError("upstream MCP operation was cancelled"))
        else:
            future.set_result(mapped_outcome)
    return (
        isinstance(outcome, BaseException)
        and _ends_session(outcome)
        or isinstance(mapped_outcome, BaseException)
        and _ends_session(mapped_outcome)
        or stream_error is not None
        and stream_error.done()
    )


async def _await_persistent_operation(operation: Awaitable[object], result: asyncio.Future[object]) -> object:
    running: Final = asyncio.ensure_future(operation)

    def cancel_operation(_: asyncio.Future[object]) -> None:
        running.cancel()

    result.add_done_callback(cancel_operation)
    try:
        (outcome,) = await asyncio.gather(running, return_exceptions=True)
        return outcome
    finally:
        result.remove_done_callback(cancel_operation)


class UpstreamSessionClosedError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("upstream MCP session closed")


class PersistentMCPSession:
    """One upstream MCP session kept open across operations.

    The SDK transport owns anyio cancel scopes that must be entered and exited by the same
    task, so a dedicated task holds the session open and serves queued operations in order.
    """

    def __init__(
        self,
        client: MCPClient,
        admission: Callable[[], AbstractAsyncContextManager[None]] | None = None,
    ) -> None:
        loop: Final = asyncio.get_running_loop()
        self._client: Final = client
        self._admission: Final = admission
        self._queue: Final[asyncio.Queue[_PendingOperation]] = asyncio.Queue(maxsize=_MAX_PENDING_OPERATIONS)
        self._ready: Final[asyncio.Future[None]] = loop.create_future()
        self._active: asyncio.Future[object] | None = None
        self._stream_error: asyncio.Future[Exception] | None = None
        self._retiring: bool = False
        self._ended: bool = False
        self._initial_callbacks: Final[_SessionCallbackMap] = client.session_callbacks()
        self._current_callbacks: _SessionCallbackMap = self._initial_callbacks
        delegated_callbacks: Final[_SessionCallbackMap] = {
            "response_hooks": (self._record_response,),
            "sampling_callback": (
                self._delegate("sampling_callback")
                if self._initial_callbacks["sampling_callback"] is not None
                else None
            ),
            "elicitation_callback": (
                self._delegate("elicitation_callback")
                if self._initial_callbacks["elicitation_callback"] is not None
                else None
            ),
            "logging_callback": (
                self._delegate("logging_callback") if self._initial_callbacks["logging_callback"] is not None else None
            ),
        }
        client.route_session_callbacks(delegated_callbacks)
        self._task: Final = loop.create_task(self._serve())

    async def _record_response(self, response: httpx2.Response) -> None:
        for hook in self._current_callbacks["response_hooks"]:
            await hook(response)

    @overload
    def _delegate(self, name: Literal["sampling_callback"]) -> SamplingFnT: ...

    @overload
    def _delegate(self, name: Literal["elicitation_callback"]) -> ElicitationFnT: ...

    @overload
    def _delegate(self, name: Literal["logging_callback"]) -> LoggingFnT: ...

    def _delegate(self, name: _SessionCallbackName) -> SamplingFnT | ElicitationFnT | LoggingFnT:
        match name:
            case "sampling_callback":

                async def sampling_callback(
                    context: ClientRequestContext, params: CreateMessageRequestParams
                ) -> CreateMessageResult | CreateMessageResultWithTools | ErrorData:
                    current_callback: Final = self._current_callbacks.get(name)
                    initial_callback: Final = self._initial_callbacks.get(name)
                    callback: Final = current_callback if current_callback is not None else initial_callback
                    if callback is None:
                        raise RuntimeError("sampling callback is unavailable")
                    return await callback(context, params)

                return sampling_callback
            case "elicitation_callback":

                async def elicitation_callback(
                    context: ClientRequestContext, params: ElicitRequestParams
                ) -> ElicitResult | ErrorData:
                    current_callback: Final = self._current_callbacks.get(name)
                    initial_callback: Final = self._initial_callbacks.get(name)
                    callback: Final = current_callback if current_callback is not None else initial_callback
                    if callback is None:
                        raise RuntimeError("elicitation callback is unavailable")
                    return await callback(context, params)

                return elicitation_callback
            case "logging_callback":

                async def logging_callback(params: LoggingMessageNotificationParams) -> None:
                    current_callback: Final = self._current_callbacks.get(name)
                    initial_callback: Final = self._initial_callbacks.get(name)
                    callback: Final = current_callback if current_callback is not None else initial_callback
                    if callback is None:
                        raise RuntimeError("logging callback is unavailable")
                    await callback(params)

                return logging_callback
        assert_never(name)

    @property
    def closed(self) -> bool:
        return self._task.done()

    @property
    def reusable(self) -> bool:
        return not self._ended and not self._retiring and not self._task.done()

    def _record_stream_error(self, stream_error: asyncio.Future[Exception]) -> None:
        self._stream_error = stream_error

    def _mark_ended(self) -> None:
        self._ended = True

    async def _serve(self) -> None:
        admission_stack: Final = AsyncExitStack()

        async def drain(session: ClientSession) -> None:
            await admission_stack.aclose()
            self._ready.set_result(None)
            while True:
                operation, future, callbacks = await self._queue.get()
                if not future.done():
                    self._active = future
                    if callbacks is not None:
                        self._current_callbacks = callbacks
                    async with self._admission() if self._admission is not None else nullcontext():
                        if not future.done() and _deliver_persistent_outcome(
                            future,
                            await _await_persistent_operation(operation(session), future),
                            self._stream_error,
                        ):
                            self._active = None
                            self._ended = True
                            return
                    self._active = None
                if self._retiring and self._queue.empty():
                    return

        try:
            if self._admission is not None:
                await admission_stack.enter_async_context(self._admission())
            (ended,) = await asyncio.gather(
                self._client.run_with_session(
                    drain,
                    quiet_on_error=True,
                    on_stream_error=self._record_stream_error,
                    on_cleanup=self._mark_ended,
                ),
                return_exceptions=True,
            )
            self._ended = True
        except asyncio.CancelledError:
            self._ended = True
            self._fail_waiters(None)
            raise
        finally:
            await admission_stack.aclose()
        self._fail_waiters(ended if isinstance(ended, Exception) else None)

    def _fail_waiters(self, cause: Exception | None) -> None:
        pending: Final = (self._ready, self._active, *(future for _, future, _ in self._drained()))
        for future in pending:
            if future is not None and not future.done():
                future.set_exception(UpstreamSessionClosedError() if cause is None else cause)

    def _drained(self) -> tuple[_PendingOperation, ...]:
        return tuple(self._queue.get_nowait() for _ in range(self._queue.qsize()))

    async def run(
        self,
        operation: Callable[[ClientSession], Awaitable[TSessionResult]],
        *,
        quiet_on_error: bool = False,
        callbacks: _SessionCallbackMap | None = None,
    ) -> TSessionResult:
        if self.closed:
            await asyncio.shield(self._ready)
            raise UpstreamSessionClosedError()
        future: Final[asyncio.Future[object]] = asyncio.get_running_loop().create_future()
        scope: Final = _operation_trace_scope(self._client.transport_type, queued=True)

        async def run_in_caller_trace(session: ClientSession) -> TSessionResult:
            with scope:
                return await operation(session)

        await self._queue.put((run_in_caller_trace, future, callbacks))
        try:
            _ = await asyncio.wait((future, self._task), return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            _ = future.cancel()
            raise
        if not future.done():
            raise UpstreamSessionClosedError()
        return cast(TSessionResult, future.result())  # cast-ok: one queue serves operations of every result type

    def close(self) -> None:
        _ = self._task.cancel()

    def retire(self) -> None:
        if self._retiring:
            return
        self._retiring = True
        if self.closed:
            return

        async def retired_operation(_: ClientSession) -> None:
            return None

        loop: Final = asyncio.get_running_loop()
        future: Final[asyncio.Future[object]] = loop.create_future()
        future.set_result(None)
        try:
            self._queue.put_nowait((retired_operation, future, None))
        except asyncio.QueueFull:
            return

    async def wait_closed(self) -> None:
        await asyncio.gather(self._task, return_exceptions=True)
