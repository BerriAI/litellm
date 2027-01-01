"""Keep upstream scope challenges ahead of Streamable HTTP response headers."""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
from dataclasses import dataclass, field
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
_MAX_CANCELLED_IDS: Final = 1000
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
    """When a request that has sent no response headers fails: 30s after it arrives, or 30s past the work it waits for.

    A call that answers within 30s keeps its session busy without giving the requests behind it more time, but it does
    not take away the time they are owed for a slow call that ended while they waited.
    """

    def __init__(self) -> None:
        self._initial = asyncio.get_running_loop().time() + _HEADER_TIMEOUT
        self._own_end = self._initial
        self._has_upstream_timeout = False
        self._holds_up_others = True
        self._slow_call_ended = float("-inf")
        self._holder: Callable[[], MCPHeaderDeadline | None] = lambda: None

    @property
    def end(self) -> float:
        holder: Final = self._holder()
        if holder is None:
            return self._own_end
        return max(self._own_end, (holder.end if holder.extended else holder._slow_call_ended) + _HEADER_TIMEOUT)

    @property
    def extended(self) -> bool:
        return self._holds_up_others and self.end > self._initial

    def extend(self, timeout: float, *, listing: bool = False) -> None:
        now: Final = asyncio.get_running_loop().time()
        if now >= self.end or (self._has_upstream_timeout and not listing):
            return
        self._has_upstream_timeout = True
        # The extra 30s lets the upstream timeout report itself first.
        self._own_end = max(self._own_end, now + timeout + _HEADER_TIMEOUT)

    def queue_behind(self, holder: Callable[[], MCPHeaderDeadline | None]) -> None:
        self._holder = holder

    def start_turn(self) -> None:
        now: Final = asyncio.get_running_loop().time()
        if self.end > self._own_end:
            self._own_end = now + _HEADER_TIMEOUT
        previous: Final = self._holder()
        if previous is not None:
            self._slow_call_ended = previous._slow_call_ended
        self._holder = lambda: None

    def end_turn(self) -> None:
        now: Final = asyncio.get_running_loop().time()
        if self.extended and now >= self._initial:
            self._slow_call_ended = now
        self._holds_up_others = False

    async def wait(self, ready: asyncio.Future[_T]) -> _T:
        loop: Final = asyncio.get_running_loop()
        while not ready.done():
            remaining = self.end - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            # The end can move while we sleep, but never to less than 30s from now.
            await asyncio.wait({ready}, timeout=min(remaining, _HEADER_TIMEOUT))
        if loop.time() < self._initial:
            self._holds_up_others = False
        return ready.result()


@contextlib.asynccontextmanager
async def session_turn(
    lock: asyncio.Lock,
    holders: dict[str, MCPHeaderDeadline],  # mutable-ok: records whose turn it is
    session_id: str,
    deadline: MCPHeaderDeadline | None,
) -> AsyncGenerator[None]:
    turn: Final = MCPHeaderDeadline() if deadline is None else deadline
    turn.queue_behind(lambda: holders.get(session_id))
    async with lock:
        turn.start_turn()
        holders[session_id] = turn  # rebind-ok: records whose turn it is
        try:
            yield
        finally:
            turn.end_turn()


@dataclass(eq=False, slots=True)
class _SessionCancellations:
    requests: int = 0
    total: int = 0
    # Only the latest, so a client that keeps cancelling can't fill the memory.
    latest_ids: deque[str | int] = field(  # mutable-ok: filled while requests wait
        default_factory=lambda: deque(maxlen=_MAX_CANCELLED_IDS)
    )


@dataclass(frozen=True, slots=True)
class WaitingRequest:
    session: _SessionCancellations
    cancellations_before: int

    @property
    def cancelled_ids(self) -> frozenset[str | int]:
        """The ids its session's client cancelled since it started waiting.

        Its own id may still be on the wire, so it is compared only once its turn comes.
        """
        since: Final = self.session.total - self.cancellations_before
        return frozenset(tuple(self.session.latest_ids)[-since:]) if since else frozenset()


class WaitingRequests:
    """Requests waiting for their session's turn, so that one its client cancels meanwhile does not run."""

    def __init__(self) -> None:
        self._sessions: dict[str, _SessionCancellations] = {}  # mutable-ok: only sessions with a request in progress

    @contextlib.contextmanager
    def track(self, session_id: str) -> Generator[WaitingRequest]:
        session: Final = self._sessions.setdefault(session_id, _SessionCancellations())
        session.requests += 1
        try:
            yield WaitingRequest(session, session.total)
        finally:
            session.requests -= 1
            if not session.requests:
                self._sessions.pop(session_id, None)

    def cancel(self, session_id: str, request_id: str | int) -> None:
        session: Final = self._sessions.get(session_id)
        if session is not None:
            session.latest_ids.append(request_id)
            session.total += 1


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
