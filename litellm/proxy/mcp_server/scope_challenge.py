"""Keep upstream scope challenges ahead of Streamable HTTP response headers."""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import TYPE_CHECKING, Final, TypeVar

from pydantic import TypeAdapter, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import Message, Send

from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError

if TYPE_CHECKING:
    from mcp.server.context import CallNext, HandlerResult, ServerRequestContext

_T = TypeVar("_T")
_HEADER_TIMEOUT: Final = 30.0
SCOPE_RESPONSE_KEY: Final = "litellm.mcp.scope_response"
_REQUEST: Final = TypeAdapter[dict[str, object]](dict[str, object])


# A rejected token is refused at once, so a call still running after this long is a slow tool: commit the response
# before a load balancer or client drops a connection that has sent nothing.
FORWARDED_TOKEN_HOLD_SECONDS: Final = 10.0

# The methods whose response is held until the upstream has judged a client-forwarded token.
HELD_READ_METHODS: Final = frozenset({"prompts/get", "resources/read"})
FORWARDED_TOKEN_METHODS: Final = HELD_READ_METHODS | {"tools/call"}

LISTING_METHODS: Final = frozenset({"tools/list", "prompts/list", "resources/list", "resources/templates/list"})


def request_method(body: bytes) -> str | None:
    try:
        method: Final = _REQUEST.validate_json(body).get("method")
    except ValidationError:
        return None
    return method if isinstance(method, str) else None


def is_tool_call_request(body: bytes) -> bool:
    return request_method(body) == "tools/call"


def is_listing_request(body: bytes) -> bool:
    return request_method(body) in LISTING_METHODS


HEADER_DEADLINE_KEY: Final = "litellm.mcp.header_deadline"


class MCPHeaderDeadline:
    """Keep the 30s header guard until a tool call or listing needs more time."""

    def __init__(self) -> None:
        self._initial = asyncio.get_running_loop().time() + _HEADER_TIMEOUT
        self._upstream = 0.0
        self._queue_end = 0.0
        self._waiter_end = 0.0
        self._on_extend: list[Callable[[float], None]] = []  # mutable-ok: active extension listeners

    @property
    def end(self) -> float:
        return max(self._initial, self._upstream, self._queue_end)

    @property
    def extended(self) -> bool:
        return self.end > self._initial

    @property
    def waiter_end(self) -> float:
        return max(self._upstream, self._waiter_end)

    @property
    def has_extended_waiters(self) -> bool:
        return self.waiter_end > self._initial

    def extend(self, timeout: float, *, listing: bool = False) -> None:
        now: Final = asyncio.get_running_loop().time()
        if now >= self.end or timeout <= 0 or not math.isfinite(now + timeout):
            return
        if self._upstream and not listing:
            return
        previous_end: Final = self.end
        self._upstream = max(self._upstream, now + timeout)
        if self.end > previous_end:
            for callback in list(self._on_extend):
                callback(self.end)

    def extend_waiters(self, timeout: float) -> None:
        now: Final = asyncio.get_running_loop().time()
        if timeout <= 0 or not math.isfinite(now + timeout):
            return
        target: Final = now + timeout
        if target > self._initial and target > self._waiter_end:
            self._waiter_end = target
            for callback in list(self._on_extend):
                callback(self.waiter_end)

    def extend_for_queue(self, holder_end: float) -> None:
        now: Final = asyncio.get_running_loop().time()
        if now >= self.end or not math.isfinite(holder_end + _HEADER_TIMEOUT):
            return
        self._queue_end = max(self._queue_end, holder_end + _HEADER_TIMEOUT)

    def finish_queue_wait(self) -> None:
        if self._queue_end:
            now: Final = asyncio.get_running_loop().time()
            self._queue_end = min(self._queue_end, now + _HEADER_TIMEOUT)

    def add_extend_listener(self, callback: Callable[[float], None]) -> None:
        self._on_extend.append(callback)

    def remove_extend_listener(self, callback: Callable[[float], None]) -> None:
        with contextlib.suppress(ValueError):
            self._on_extend.remove(callback)

    async def wait(self, ready: asyncio.Future[_T]) -> _T:
        loop: Final = asyncio.get_running_loop()
        while not ready.done():
            remaining = self.end - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait({ready}, timeout=remaining)
        return ready.result()


class _SessionDeadlineSlot:
    def __init__(self) -> None:
        self.holder: MCPHeaderDeadline | None = None
        self.waiters: list[MCPHeaderDeadline] = []  # mutable-ok: queued same-session waiters


class _SessionDeadlineGuard:
    def __init__(
        self,
        tracker: SessionDeadlineTracker,
        lock: asyncio.Lock,
        session_id: str,
        deadline: MCPHeaderDeadline | None,
    ) -> None:
        self._tracker = tracker
        self._lock = lock
        self._session_id = session_id
        self._deadline = deadline
        self._slot: _SessionDeadlineSlot | None = None
        self._previous_holder: MCPHeaderDeadline | None = None
        self._propagate: Callable[[float], None] | None = None

    async def __aenter__(self) -> None:
        slot: Final = self._tracker.slot_for(self._session_id)
        self._slot = slot
        deadline: Final = self._deadline

        if deadline is not None:
            slot.waiters.append(deadline)
            if slot.holder is not None and slot.holder.has_extended_waiters:
                deadline.extend_for_queue(slot.holder.waiter_end)

        try:
            await self._lock.acquire()
        except BaseException:
            if deadline is not None:
                with contextlib.suppress(ValueError):
                    slot.waiters.remove(deadline)
            self._tracker.prune_if_empty(self._session_id, slot)
            raise

        if deadline is not None:
            with contextlib.suppress(ValueError):
                slot.waiters.remove(deadline)
            deadline.finish_queue_wait()

        self._previous_holder = slot.holder
        slot.holder = deadline

        def _propagate(new_end: float) -> None:
            for waiter in list(slot.waiters):
                waiter.extend_for_queue(new_end)

        self._propagate = _propagate
        if deadline is not None:
            deadline.add_extend_listener(_propagate)
            if deadline.has_extended_waiters:
                _propagate(deadline.waiter_end)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        deadline: Final = self._deadline
        if deadline is not None and self._propagate is not None:
            deadline.remove_extend_listener(self._propagate)
        slot: Final = self._slot
        if slot is not None:
            if slot.holder is deadline:
                slot.holder = self._previous_holder
            self._tracker.prune_if_empty(self._session_id, slot)
        self._lock.release()


class SessionDeadlineTracker:
    """Propagate an extended lock holder's header deadline to queued same-session waiters."""

    def __init__(self) -> None:
        self._slots: dict[str, _SessionDeadlineSlot] = {}  # mutable-ok: active stateful session slots

    def slot_for(self, session_id: str) -> _SessionDeadlineSlot:
        return self._slots.setdefault(session_id, _SessionDeadlineSlot())

    def prune_if_empty(self, session_id: str, slot: _SessionDeadlineSlot) -> None:
        if slot.holder is None and not slot.waiters:
            self._slots.pop(session_id, None)

    def discard(self, session_id: str) -> None:
        self._slots.pop(session_id, None)

    def acquire(
        self,
        lock: asyncio.Lock,
        session_id: str,
        deadline: MCPHeaderDeadline | None,
    ) -> _SessionDeadlineGuard:
        return _SessionDeadlineGuard(self, lock, session_id, deadline)


def header_deadline(scope: Mapping[str, object]) -> MCPHeaderDeadline | None:
    value: Final = scope.get(HEADER_DEADLINE_KEY)
    return value if isinstance(value, MCPHeaderDeadline) else None


class OAuthScopeResponse:
    def __init__(
        self,
        send: Send,
        base_url: str,
        request_path: str | None,
        reauthorize_as: str | None = None,
        forwarded_token_server: str | None = None,
        forwarded_token_hold_seconds: float | None = FORWARDED_TOKEN_HOLD_SECONDS,
    ) -> None:
        self._send = send
        self._base_url = base_url
        self._request_path = request_path
        self._reauthorize_as = reauthorize_as
        self._forwarded_token_server = forwarded_token_server
        self._forwarded_token_hold_seconds = forwarded_token_hold_seconds
        self._ready = asyncio.Event()
        self._lock = asyncio.Lock()
        self._challenge: MCPUpstreamAuthError | None = None
        self._closed = False

    @property
    def pending(self) -> bool:
        return not self._ready.is_set()

    @property
    def awaits_forwarded_token(self) -> bool:
        return self._forwarded_token_server is not None

    def allow(self) -> None:
        self._ready.set()

    def deny(self, error: MCPUpstreamAuthError) -> None:
        if error.client_reauth and error.status_code == 401:
            self._note_rejected_forwarded_token()
        elif self._is_gateway_challenge(error):
            self._refuse(error)

    @staticmethod
    def _is_gateway_challenge(error: MCPUpstreamAuthError) -> bool:
        if error.status_code == 401:
            return error.managed_reauth or error.local_challenge
        if error.status_code == 403:
            return error.required_scope is not None
        return False

    def deny_reauth(self) -> None:
        self._challenge_as_listing(self._reauthorize_as)

    def _note_rejected_forwarded_token(self) -> None:
        """Challenge once the request's handler is done: answering sooner cancels it before it logs the failure."""
        if self.pending and self._forwarded_token_server is not None:
            self._challenge = self._listing_challenge(self._forwarded_token_server)

    def _challenge_as_listing(self, server_name: str | None) -> None:
        if server_name is not None:
            self._refuse(self._listing_challenge(server_name))

    @staticmethod
    def _listing_challenge(server_name: str) -> MCPUpstreamAuthError:
        return MCPUpstreamAuthError(
            status_code=401, www_authenticate=None, server_name=server_name, managed_reauth=True
        )

    def _refuse(self, error: MCPUpstreamAuthError) -> None:
        if self.pending:
            self._challenge = (
                MCPUpstreamAuthError(
                    status_code=error.status_code,
                    www_authenticate=error.www_authenticate,
                    server_name=self._reauthorize_as,
                    required_scope=error.required_scope,
                    server_id=error.server_id,
                    public_detail=error.public_detail,
                    managed_reauth=error.managed_reauth,
                )
                if self._reauthorize_as is not None and error.managed_reauth
                else error
            )
            self._ready.set()

    async def _wait_until_ready(self) -> None:
        if self._forwarded_token_server is None:
            await self._ready.wait()
            return
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._ready.wait(), self._forwarded_token_hold_seconds)
        self.allow()

    async def __call__(self, message: Message) -> None:
        async with self._lock:
            if self._closed:
                return
            try:
                if message["type"] == "http.response.start":
                    if message["status"] != 200:
                        self.allow()
                    await self._wait_until_ready()
                    if self._challenge is not None:
                        error: Final = self._challenge.to_http_exception(self._base_url, self._request_path)
                        response: Final = JSONResponse(
                            status_code=error.status_code, content={"detail": error.detail}, headers=error.headers
                        )
                        self._closed = True
                        await self._send(
                            {
                                "type": "http.response.start",
                                "status": response.status_code,
                                "headers": response.raw_headers,
                            }
                        )
                        await self._send({"type": "http.response.body", "body": bytes(response.body)})
                        return
                await self._send(message)
            except BaseException:
                self._closed = True
                raise


def scope_response_from_request(request: object) -> OAuthScopeResponse | None:
    if not isinstance(request, Request):
        return None
    response: Final = request.scope.get(SCOPE_RESPONSE_KEY)
    return response if isinstance(response, OAuthScopeResponse) else None


async def finish_scope_response(context: ServerRequestContext[object, object], call_next: CallNext) -> HandlerResult:
    response: Final = scope_response_from_request(context.request)
    try:
        return await call_next(context)
    finally:
        if response is not None:
            response.allow()
