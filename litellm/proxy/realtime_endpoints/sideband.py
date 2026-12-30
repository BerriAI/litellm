"""Proxy-owned sideband connections for WebRTC voice sessions.

WebRTC audio and events go from the caller to the provider without passing through the proxy,
so the proxy opens its own sideband WebSocket to the same session and meters it through the
WebSocket session route, with a client that never speaks.
"""

import asyncio
import logging
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias

from starlette.datastructures import URL, Headers
from starlette.websockets import WebSocketDisconnect

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, json_loaded
from litellm.litellm_core_utils.realtime_errors import refused_handshake_status

SIDEBAND_ATTACH_TIMEOUT_SECONDS: Final = 10.0
_SIDEBAND_WIND_DOWN_SECONDS: Final = 5.0
_SIDEBAND_REJOIN_DELAYS_SECONDS: Final = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0)
_RETRYABLE_REFUSALS: Final = frozenset({408, 429})
_CALL_ENDED_STATUS: Final = 404
_SIDEBAND_MAX_REJOINS: Final = 10
_SIDEBAND_MAX_OWN_REFUSALS: Final = 3

_SIDEBAND_TASKS: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: holds each task until it finishes
_SIDEBAND_SUPERVISORS: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: holds each task until it finishes


def _event(data: str) -> Mapping[str, object]:
    try:
        return as_str_mapping(json_loaded(data)) or {}
    except ValueError:
        return {}


def _event_type(data: str) -> object:
    return _event(data).get("type")


def _says_call_is_gone(data: str) -> bool:
    """Whether the frame is the route's notice that the provider no longer has the call or will not let it be joined."""
    error: Final = as_str_mapping(_event(data).get("error"))
    status: Final = None if error is None else refused_handshake_status(error.get("message"))
    return status is not None and 400 <= status < 500 and status not in _RETRYABLE_REFUSALS


def webrtc_calls_are_metered(general_settings: Mapping[str, object]) -> bool:
    setting: Final = general_settings.get("meter_webrtc_calls")
    return setting is not False and not (isinstance(setting, str) and setting.strip().lower() == "false")


SESSION_NOT_ADMITTED_CODE: Final = "session_not_admitted"


def _says_proxy_refused(data: str) -> bool:
    """Whether the frame is the route's notice that the proxy turned the session away before asking the provider."""
    error: Final = as_str_mapping(_event(data).get("error"))
    return error is not None and error.get("code") == SESSION_NOT_ADMITTED_CODE


def _is_session_event(data: str) -> bool:
    """Whether the frame is an event of the session, and not the route's notice that it could not join."""
    return _event_type(data) not in (None, "error")


def _error_message(text: str) -> str:
    """The message an error frame carries, or the text as it is when it is no error frame, such as a close reason."""
    error: Final = as_str_mapping(_event(text).get("error"))
    message: Final = None if error is None else error.get("message")
    return message if isinstance(message, str) else text


@dataclass(frozen=True, slots=True)
class _Settlement:
    joined: bool
    reason: str


class SidebandClientWebSocket:
    """Stands in for the caller's socket on a session the proxy only listens to."""

    def __init__(self, path: str, *, joins_on_session_event: bool = False) -> None:
        self.scope: Final[Mapping[str, object]] = {"type": "websocket", "path": path, "headers": ()}
        self._joins_on_session_event: Final = joins_on_session_event
        self.headers: Final = Headers()
        self.url: Final = URL(path)
        self._closed: Final = asyncio.Event()
        self._settled: Final = asyncio.Event()
        self._settlement: Final[list[_Settlement]] = []  # mutable-ok: written once, by the first frame or the close
        self._ended: Final = asyncio.Event()
        self._gone: Final = asyncio.Event()
        self._refused_by_proxy: Final = asyncio.Event()
        self._billed: Final[list[float]] = []  # mutable-ok: written once, when the session reports what it billed

    @property
    def call_gone(self) -> bool:
        """Whether the provider refused this session in a way that trying again cannot change."""
        return self._gone.is_set()

    @property
    def refused_by_proxy(self) -> bool:
        """Whether the proxy turned this session away itself, as it does for a key at its rate limit or over budget."""
        return self._refused_by_proxy.is_set()

    @property
    def refused(self) -> bool:
        """Whether the session ended or was turned away before its relay to the provider ran."""
        return bool(self._settlement) and not self._settlement[0].joined

    @property
    def refusal(self) -> str | None:
        """Why the session was turned away, as the route said it, or None when it was not."""
        return _error_message(self._settlement[0].reason) if self.refused else None

    @property
    def billed_seconds(self) -> float:
        """The seconds of the call this session billed, for a provider that bills by the second."""
        return sum(self._billed)

    def bill_seconds(self, seconds: float) -> None:
        self._billed.append(seconds)

    @property
    def session_ended(self) -> bool:
        """Whether the provider said the session is over, so there is nothing left to rejoin."""
        return self._ended.is_set()

    async def session_ends(self) -> None:
        await self._ended.wait()

    def settle(self, joined: bool, reason: str = "") -> None:
        if not self._settled.is_set():
            self._settlement.append(_Settlement(joined=joined, reason=reason))
            self._settled.set()

    async def joined(self, timeout: float = SIDEBAND_ATTACH_TIMEOUT_SECONDS) -> bool:
        """Whether the relay to the provider started, so the session's usage will be seen."""
        try:
            await asyncio.wait_for(self._settled.wait(), timeout)
        except asyncio.TimeoutError:
            return False
        return self._settlement[0].joined

    async def receive_text(self) -> str:
        # The relay reads its client only once the provider accepted the connection.
        if not self._joins_on_session_event:
            self.settle(not self._closed.is_set())
        await self._closed.wait()
        raise WebSocketDisconnect(code=1000)

    async def send_text(self, data: str) -> None:
        if _event_type(data) == "session.closed":
            self._ended.set()
        if _says_call_is_gone(data):
            self._gone.set()
        if _says_proxy_refused(data):
            self._refused_by_proxy.set()
        self.settle(_is_session_event(data), data)

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self._closed.set()
        self.settle(False, reason or f"closed with code {code}")


SidebandSession: TypeAlias = Callable[[SidebandClientWebSocket, float], Coroutine[object, object, None]]


def realtime_call_id(location: str | None) -> str | None:
    """Read the call id from the `Location` header of a created Realtime WebRTC call."""
    if not location:
        return None
    call_id: Final = location.rstrip("/").rsplit("/", 1)[-1]
    return call_id if call_id.startswith("rtc_") else None


@dataclass(frozen=True, slots=True)
class _JoinedSession:
    client: SidebandClientWebSocket
    task: asyncio.Task[None]


async def _joined_session(
    path: str,
    start: SidebandSession,
    metered_seconds: float,
    timeout: float,
    wind_down: float,
    *,
    joins_on_session_event: bool = False,
) -> _JoinedSession | SidebandClientWebSocket:
    """Run one metering session in the background and hand it back once it joined the call, or its client if not.

    A refused session gets `wind_down` seconds to release its budget hold and parallel slot before it is stopped.
    One that is still on its way to the provider is stopped at once, so it cannot join and bill a call given up on.
    """
    client: Final = SidebandClientWebSocket(path, joins_on_session_event=joins_on_session_event)
    task: Final = asyncio.create_task(start(client, metered_seconds))
    _SIDEBAND_TASKS.add(task)
    task.add_done_callback(_SIDEBAND_TASKS.discard)
    task.add_done_callback(lambda _finished: client.settle(False, "the session ended before it started"))
    if await client.joined(timeout):
        return _JoinedSession(client=client, task=task)
    refused: Final = client.refused
    await client.close(reason=f"the session did not start within {timeout:g}s")
    finished, _ = await asyncio.wait({task}, timeout=wind_down if refused else 0)
    if not finished:
        _ = task.cancel()
    return client


@dataclass(frozen=True, slots=True)
class _GaveUp:
    last_refusal: str


@dataclass(frozen=True, slots=True)
class _TurnedAway:
    last_refusal: str


@dataclass(frozen=True, slots=True)
class _CallGone:
    refusal: str


async def _rejoined(
    path: str,
    start: SidebandSession,
    metered_seconds: float,
    delays: Sequence[float],
    own_refusals_left: int = _SIDEBAND_MAX_OWN_REFUSALS,
    last_refusal: str = "no rejoin was tried",
    *,
    joins_on_session_event: bool = False,
) -> _JoinedSession | _GaveUp | _TurnedAway | _CallGone:
    """Try to rejoin the call after each delay, until one try joins, the provider says the call is gone, or none are left.

    A try the proxy refuses itself never asks the provider whether the call is still running, and a call that ended
    looks the same as one that dropped. So only `own_refusals_left` such tries are made, and running out of them
    leaves it unknown whether the call ended.
    """
    if own_refusals_left <= 0:
        return _TurnedAway(last_refusal=last_refusal)
    if not delays:
        return _GaveUp(last_refusal=last_refusal)
    await asyncio.sleep(delays[0])
    attempt: Final = await _joined_session(
        path,
        start,
        metered_seconds,
        SIDEBAND_ATTACH_TIMEOUT_SECONDS,
        _SIDEBAND_WIND_DOWN_SECONDS,
        joins_on_session_event=joins_on_session_event,
    )
    if isinstance(attempt, _JoinedSession):
        return attempt
    if attempt.call_gone:
        return _CallGone(refusal=attempt.refusal or "")
    return await _rejoined(
        path,
        start,
        metered_seconds,
        delays[1:],
        own_refusals_left - (1 if attempt.refused_by_proxy else 0),
        attempt.refusal or last_refusal,
        joins_on_session_event=joins_on_session_event,
    )


def _log_gave_up(call_id: str, path: str, why: str, level: int = logging.WARNING) -> None:
    verbose_proxy_logger.log(
        level,
        "The proxy's sideband stopped rejoining %s on %s, so the call is not metered if it is still running: %s",
        call_id,
        path,
        why,
    )


async def _stay_joined(
    path: str,
    call_id: str,
    start: SidebandSession,
    joined: _JoinedSession,
    metered_seconds: float,
    rejoins_left: int,
    rejoin_delays: Sequence[float],
    *,
    joins_on_session_event: bool = False,
) -> None:
    """Rejoin the call each time its metering session drops, until the provider says the call is over.

    The call runs between the caller and the provider, so a dropped sideband does not end it, and the proxy
    never ends it either. A provider that answers a rejoin with 404 no longer has the call, which is how calls end,
    so that refusal stops the rejoins quietly. A stop the proxy makes without asking the provider, at its own limits
    or after its last rejoin, is logged at info, since a call that just ended looks the same.

    A session is told the seconds the sessions before it billed, since a provider that bills by the second
    reports a running total for the whole call.
    """
    _ = await asyncio.wait({joined.task})
    if joined.client.session_ended:
        return
    if rejoins_left <= 0:
        _log_gave_up(call_id, path, f"it dropped again after {_SIDEBAND_MAX_REJOINS} rejoins", logging.INFO)
        return
    now_metered_seconds: Final = metered_seconds + joined.client.billed_seconds
    match await _rejoined(
        path, start, now_metered_seconds, rejoin_delays, joins_on_session_event=joins_on_session_event
    ):
        case _JoinedSession() as rejoined:
            await _stay_joined(
                path,
                call_id,
                start,
                rejoined,
                now_metered_seconds,
                rejoins_left - 1,
                rejoin_delays,
                joins_on_session_event=joins_on_session_event,
            )
        case _GaveUp(last_refusal=last_refusal):
            _log_gave_up(call_id, path, last_refusal)
        case _TurnedAway(last_refusal=last_refusal):
            verbose_proxy_logger.info(
                "The proxy's own limits turned away the sideband's rejoins of %s on %s, "
                "so the call has either ended or is running unmetered: %s",
                call_id,
                path,
                last_refusal,
            )
        case _CallGone(refusal=refusal) if refused_handshake_status(refusal) != _CALL_ENDED_STATUS:
            _log_gave_up(call_id, path, refusal)
        case _CallGone():
            return


async def join_sideband(
    path: str,
    call_id: str,
    start: SidebandSession,
    timeout: float = SIDEBAND_ATTACH_TIMEOUT_SECONDS,
    wind_down: float = _SIDEBAND_WIND_DOWN_SECONDS,
    rejoin_delays: Sequence[float] = _SIDEBAND_REJOIN_DELAYS_SECONDS,
    *,
    joins_on_session_event: bool = False,
) -> bool:
    """Meter a call from a session `start` opens on a sideband client, and say whether it joined the call.

    `start` also gets the seconds of the call earlier sessions billed, for a provider whose usage is a
    running total. A session reports its own on the client with `bill_seconds`.

    A session joins once its relay to the provider runs, or with `joins_on_session_event` only once the provider
    sent an event of the session, since a hop between the proxy and the provider can accept a socket it then closes.

    A call whose sideband did not join would run unmetered, so its creator refuses it. Once joined, the
    sideband is reopened when it drops while the call is still running, after each of `rejoin_delays` in turn.
    """
    joined: Final = await _joined_session(
        path, start, 0.0, timeout, wind_down, joins_on_session_event=joins_on_session_event
    )
    if not isinstance(joined, _JoinedSession):
        verbose_proxy_logger.warning(
            "The proxy's sideband could not join %s on %s to meter it: %s", call_id, path, joined.refusal
        )
        return False
    supervisor: Final = asyncio.create_task(
        _stay_joined(
            path,
            call_id,
            start,
            joined,
            0.0,
            _SIDEBAND_MAX_REJOINS,
            rejoin_delays,
            joins_on_session_event=joins_on_session_event,
        )
    )
    _SIDEBAND_SUPERVISORS.add(supervisor)
    supervisor.add_done_callback(_SIDEBAND_SUPERVISORS.discard)
    return True


def run_detached(work: Coroutine[object, object, None]) -> None:
    task: Final = asyncio.create_task(work)
    _SIDEBAND_TASKS.add(task)
    task.add_done_callback(_SIDEBAND_TASKS.discard)


async def end_call(path: str, end: SidebandSession, timeout: float = SIDEBAND_ATTACH_TIMEOUT_SECONDS) -> bool:
    """End a call its metering sideband could not join, from a session `end` opens to close it and bill what it cost.

    True once the provider says the call is over. That session goes on in the background, so its billing still lands
    while the caller is not kept waiting for the provider to close the socket.
    """
    client: Final = SidebandClientWebSocket(path)
    task: Final = asyncio.create_task(end(client, 0.0))
    _SIDEBAND_TASKS.add(task)
    task.add_done_callback(_SIDEBAND_TASKS.discard)
    ended: Final = asyncio.create_task(client.session_ends())
    _ = await asyncio.wait({task, ended}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
    _ = ended.cancel()
    return client.session_ended
