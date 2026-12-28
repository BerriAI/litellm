"""Carries a session's connection to a database over a WebSocket. LiteLLM logs in, so the agent never has a password."""

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final, Protocol, TypeAlias

import anyio
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_sessions.errors import SessionRefusal, refusal_status
from litellm.proxy.agent_sessions.gate import AdmittedSession
from litellm.proxy.services.call_log import ServiceCall
from litellm.proxy.services.catalog import Service, base_url, given_service
from litellm.proxy.services.keys import Login, SharedKeys
from litellm.types.proxy.services import PostgresService

MAX_OPEN_CONNECTIONS: Final = 20
RECHECK_SECONDS: Final = 30.0
_GOODBYE_SECONDS: Final = 10.0

_TOO_MANY: Final = SessionRefusal(
    "too_many_connections", f"This run already has {MAX_OPEN_CONNECTIONS} database connections open"
)


class Done(Protocol):
    """One step of a connection. It never holds the text of a statement or a value from the database."""

    @property
    def action(self) -> str: ...
    @property
    def rows(self) -> int | None: ...
    @property
    def failure(self) -> str | None: ...


class Tunnel(Protocol):
    def send(self, sent: bytes) -> Awaitable[bool]: ...
    def finish(self) -> Awaitable[None]: ...
    def receive(self) -> Awaitable[tuple[bytes, Sequence[Done]]]: ...
    def close(self) -> None: ...


OpenTunnel: TypeAlias = Callable[[PostgresService, Login], Tunnel]
Admit: TypeAlias = Callable[[], Awaitable[AdmittedSession | None]]


@dataclass(frozen=True, slots=True)
class ReadyTunnel:
    service: Service
    definition: PostgresService
    login: Login


class ServiceTunnels:
    __slots__ = ("_configured", "_keys", "_log", "_open", "_open_tunnel", "_recheck_seconds")

    def __init__(
        self,
        *,
        keys: SharedKeys,
        configured: Callable[[], Mapping[str, Service]],
        open_tunnel: OpenTunnel,
        log: Callable[[UserAPIKeyAuth, ServiceCall], Awaitable[None]],
        recheck_seconds: float = RECHECK_SECONDS,
    ) -> None:
        self._keys: Final = keys
        self._configured: Final = configured
        self._open_tunnel: Final = open_tunnel
        self._log: Final = log
        self._recheck_seconds: Final = recheck_seconds
        self._open: Final[Counter[str]] = Counter()  # mutable-ok: counts the connections open right now

    async def serve(
        self, websocket: WebSocket, name: str, auth: UserAPIKeyAuth, session: AdmittedSession, admit: Admit
    ) -> SessionRefusal | None:
        """Lets the client in and carries its connection until it ends, or says why the client can't be let in."""
        started_at: Final = datetime.now(timezone.utc)
        with self._counted(session.grant.session_id) as open_connections:
            ready: Final = _TOO_MANY if open_connections > MAX_OPEN_CONNECTIONS else await self._ready(name, session)
            if isinstance(ready, SessionRefusal):
                await self._log(
                    auth, _call(name, "connect", f"refused, {ready.code}", refusal_status(ready), started_at)
                )
                return ready
            await websocket.accept()
            await self._carry(websocket, ready, auth, admit)
        if websocket.client_state == websocket.application_state == WebSocketState.CONNECTED:
            await websocket.close()
        return None

    async def _ready(self, name: str, session: AdmittedSession) -> ReadyTunnel | SessionRefusal:
        service: Final = given_service(session, self._configured(), name)
        if isinstance(service, SessionRefusal):
            return service
        definition: Final = service.definition
        if not isinstance(definition, PostgresService):
            return SessionRefusal(
                "request_not_allowed", f"{name} is an HTTP API. Send requests to {base_url(name)} instead"
            )
        login: Final = await self._keys.login(definition)
        return login if isinstance(login, SessionRefusal) else ReadyTunnel(service, definition, login)

    async def _carry(self, websocket: WebSocket, ready: ReadyTunnel, auth: UserAPIKeyAuth, admit: Admit) -> None:
        tunnel: Final = self._open_tunnel(ready.definition, ready.login)
        asked: Final = _LastAsked()
        try:
            async with anyio.create_task_group() as helpers:
                helpers.start_soon(_from_client, websocket, tunnel, asked)
                helpers.start_soon(self._watch, ready, tunnel, auth, admit)
                await self._to_client(websocket, tunnel, ready, auth, asked)
                helpers.cancel_scope.cancel()
        finally:
            tunnel.close()

    @contextmanager
    def _counted(self, session_id: str) -> Generator[int]:
        self._open[session_id] += 1
        try:
            yield self._open[session_id]
        finally:
            self._open[session_id] -= 1
            if self._open[session_id] <= 0:
                del self._open[session_id]

    async def _to_client(
        self, websocket: WebSocket, tunnel: Tunnel, ready: ReadyTunnel, auth: UserAPIKeyAuth, asked: "_LastAsked"
    ) -> None:
        while True:
            answer, steps = await tunnel.receive()
            for step in steps:
                await self._log(auth, _step_call(ready.definition.name, step, asked.at))
            if not answer:
                return
            if websocket.client_state == WebSocketState.CONNECTED:
                try:
                    await websocket.send_bytes(answer)
                except (WebSocketDisconnect, RuntimeError):
                    # The client left. The rest is still read, so what its last statement did is logged
                    continue

    async def _watch(self, ready: ReadyTunnel, tunnel: Tunnel, auth: UserAPIKeyAuth, admit: Admit) -> None:
        """Ends the connection as soon as a new one would be refused, or the service was changed."""
        try:
            while (ended := await self._reason_to_end(ready, admit)) is None:
                pass
            await self._log(auth, _call(ready.definition.name, "disconnect", ended, 403, datetime.now(timezone.utc)))
        finally:
            tunnel.close()

    async def _reason_to_end(self, ready: ReadyTunnel, admit: Admit) -> str | None:
        await asyncio.sleep(self._recheck_seconds)
        session: Final = await admit()
        if session is None:
            return "the session ended"
        service: Final = given_service(session, self._configured(), ready.definition.name)
        if isinstance(service, SessionRefusal):
            return f"refused, {service.code}"
        return None if service == ready.service else "the service was changed"


class _LastAsked:
    """When the client last sent something, which is when a statement that ends now was asked for."""

    __slots__ = ("at",)

    def __init__(self) -> None:
        self.now()

    def now(self) -> None:
        self.at: datetime = datetime.now(timezone.utc)


async def _from_client(websocket: WebSocket, tunnel: Tunnel, asked: _LastAsked) -> None:
    while (sent := await _next_bytes(websocket)) is not None:
        asked.now()
        if not await tunnel.send(sent):
            return
    await tunnel.finish()
    await asyncio.sleep(_GOODBYE_SECONDS)
    tunnel.close()


async def _next_bytes(websocket: WebSocket) -> bytes | None:
    """``None`` when the client left, or sent text, which no Postgres client does."""
    try:
        message: Final = await websocket.receive()
    except RuntimeError:
        return None
    sent: Final[object] = message.get("bytes")
    return sent if isinstance(sent, bytes) else None


def _step_call(name: str, step: Done, asked_at: datetime) -> ServiceCall:
    if step.failure is not None:
        return _call(name, step.action, f"failed, {step.failure}", 502 if step.action != "statement" else 400, asked_at)
    return _call(name, step.action, "done" if step.rows is None else f"{step.rows} rows", 200, asked_at)


def _call(name: str, action: str, outcome: str, status_code: int, started_at: datetime) -> ServiceCall:
    return ServiceCall(service=name, request=action, outcome=outcome, status_code=status_code, started_at=started_at)
