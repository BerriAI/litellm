"""Proxy-owned sideband connections for WebRTC voice sessions.

WebRTC audio and events go from the caller to the provider without passing through the proxy,
so the proxy opens its own sideband WebSocket to the same session and meters it through the
WebSocket session route, with a client that never speaks.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol, TypeAlias

from starlette.datastructures import URL, Headers
from starlette.websockets import WebSocketDisconnect

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, json_loaded
from litellm.litellm_core_utils.realtime_errors import refused_handshake_status

SIDEBAND_ATTACH_TIMEOUT_SECONDS: Final = 10.0
_SIDEBAND_WIND_DOWN_SECONDS: Final = 5.0
_SIDEBAND_REJOIN_DELAYS_SECONDS: Final = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0)
_RETRYABLE_REFUSALS: Final = frozenset({408, 429})
_SIDEBAND_MAX_REJOINS: Final = 10
_SIDEBAND_MAX_OWN_REFUSALS: Final = 3
SIDEBAND_CLAIM_TTL_SECONDS: Final = 15
SIDEBAND_CLAIM_RENEW_SECONDS: Final = 5.0
_SIDEBAND_CLAIM_KEY_PREFIX: Final = "realtime_call_sideband:"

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


class SidebandClientWebSocket:
    """Stands in for the caller's socket on a session the proxy only listens to."""

    def __init__(self, path: str) -> None:
        self.scope: Final[Mapping[str, object]] = {"type": "websocket", "path": path, "headers": ()}
        self.headers: Final = Headers()
        self.url: Final = URL(path)
        self._closed: Final = asyncio.Event()
        self._settled: Final = asyncio.Event()
        self._joined: Final[list[bool]] = []  # mutable-ok: written once, when the first frame or the close arrives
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
        return self._joined == [False]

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

    def settle(self, joined: bool) -> None:
        if not self._settled.is_set():
            self._joined.append(joined)
            self._settled.set()

    async def joined(self, timeout: float = SIDEBAND_ATTACH_TIMEOUT_SECONDS) -> bool:
        """Whether the relay to the provider started, so the session's usage will be seen."""
        try:
            await asyncio.wait_for(self._settled.wait(), timeout)
        except asyncio.TimeoutError:
            return False
        return self._joined == [True]

    async def receive_text(self) -> str:
        # The relay reads its client only once the provider accepted the connection.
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
        self.settle(_is_session_event(data))

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self._closed.set()
        self.settle(False)


SidebandSession: TypeAlias = Callable[[SidebandClientWebSocket, float], Coroutine[object, object, None]]
SidebandHold: TypeAlias = Callable[
    [Coroutine[object, object, None], Callable[[], None]], Coroutine[object, object, None]
]


@dataclass(frozen=True, slots=True)
class SidebandJoined:
    pass


@dataclass(frozen=True, slots=True)
class SidebandAlreadyAttached:
    pass


@dataclass(frozen=True, slots=True)
class SidebandClaimsUnreachable:
    pass


@dataclass(frozen=True, slots=True)
class SidebandCallGone:
    pass


@dataclass(frozen=True, slots=True)
class SidebandRefusedByProxy:
    pass


@dataclass(frozen=True, slots=True)
class SidebandNotJoined:
    pass


SidebandJoin: TypeAlias = SidebandJoined | SidebandCallGone | SidebandRefusedByProxy | SidebandNotJoined
CallSidebandStart: TypeAlias = SidebandJoin | SidebandAlreadyAttached | SidebandClaimsUnreachable


class SidebandClaimStore(Protocol):
    async def async_set_cache(self, key: str, value: object, *, nx: bool, ttl: int) -> object: ...

    async def async_get_cache(self, key: str) -> object: ...

    async def async_delete_cache(self, key: str) -> object: ...


@dataclass(frozen=True, slots=True)
class SidebandClaim:
    key: str
    claimant: str


class SidebandClaims:
    """Lets one sideband meter a call across the proxy's workers.

    A claim is taken in the shared store when there is one, and in this worker when there is none. While the
    shared store is unreachable a claim is refused, or taken in this worker when `fall_back_here` asks for that.
    The shared claim lapses after `SIDEBAND_CLAIM_TTL_SECONDS` unless its sideband renews it, so a worker that
    stops mid-call frees the call for a new attach. A renewal takes back a claim the store lost, and stops its
    sideband once another sideband holds the claim, so a call that lost its claim is metered once again.
    """

    def __init__(
        self,
        shared_store: Callable[[], SidebandClaimStore | None],
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._shared_store: Final = shared_store
        self._sleep: Final = sleep
        self._here: Final[dict[str, str]] = {}  # mutable-ok: holds each claim this worker took until it is released

    async def claim(
        self, call_id: str, *, fall_back_here: bool
    ) -> SidebandClaim | SidebandAlreadyAttached | SidebandClaimsUnreachable:
        claim: Final = SidebandClaim(key=f"{_SIDEBAND_CLAIM_KEY_PREFIX}{call_id}", claimant=uuid.uuid4().hex)
        if claim.key in self._here:
            return SidebandAlreadyAttached()
        self._here[claim.key] = claim.claimant
        claimant: Final = await self._shared_claimant(claim)
        if claimant == claim.claimant or (claimant is None and fall_back_here):
            return claim
        self._forget_here(claim)
        return SidebandClaimsUnreachable() if claimant is None else SidebandAlreadyAttached()

    async def held_while(
        self, claim: SidebandClaim, running: Coroutine[object, object, None], stop: Callable[[], None]
    ) -> None:
        """Renew the claim while `running` runs, `stop` it once another sideband holds the claim, and release
        the claim once it ends."""
        renewal: Final = asyncio.create_task(self._renewed(claim, stop))
        try:
            await running
        finally:
            _ = renewal.cancel()
            _ = await asyncio.wait({renewal})
            await self.release(claim)

    async def release(self, claim: SidebandClaim) -> None:
        self._forget_here(claim)
        store: Final = self._shared_store()
        if store is None:
            return
        try:
            if await store.async_get_cache(claim.key) == claim.claimant:
                _ = await store.async_delete_cache(claim.key)
        except Exception as e:  # noqa: BLE001  # a claim left behind lapses once nobody renews it
            verbose_proxy_logger.warning("Realtime sideband: releasing a shared call claim failed: %s", e)

    def _forget_here(self, claim: SidebandClaim) -> None:
        if self._here.get(claim.key) == claim.claimant:
            del self._here[claim.key]

    async def _shared_claimant(self, claim: SidebandClaim) -> object:
        """Who holds the claim in the shared store, or None when the store could not say."""
        store: Final = self._shared_store()
        if store is None:
            return claim.claimant
        try:
            _ = await store.async_set_cache(claim.key, claim.claimant, nx=True, ttl=SIDEBAND_CLAIM_TTL_SECONDS)
            return await store.async_get_cache(claim.key)
        except Exception as e:  # noqa: BLE001  # an unreachable store is an answer the caller decides on
            verbose_proxy_logger.warning("Realtime sideband: the shared call claim store is unreachable: %s", e)
            return None

    async def _renewed(self, claim: SidebandClaim, stop: Callable[[], None]) -> None:
        while True:
            await self._sleep(SIDEBAND_CLAIM_RENEW_SECONDS)
            if not await self._renew(claim):
                verbose_proxy_logger.warning(
                    "Realtime sideband: another sideband meters %s, so this one stops", claim.key
                )
                stop()
                return

    async def _renew(self, claim: SidebandClaim) -> bool:
        """Whether the sideband still holds its claim after renewing it, or taking it back when the store lost it."""
        store: Final = self._shared_store()
        if store is None:
            return True
        try:
            stored: Final = await store.async_get_cache(claim.key)
            if stored is None:
                return await self._shared_claimant(claim) in (claim.claimant, None)
            if stored != claim.claimant:
                return False
            _ = await store.async_set_cache(claim.key, claim.claimant, nx=False, ttl=SIDEBAND_CLAIM_TTL_SECONDS)
        except Exception as e:  # noqa: BLE001  # the next renewal tries again before the claim lapses
            verbose_proxy_logger.warning("Realtime sideband: renewing a shared call claim failed: %s", e)
        return True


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
) -> _JoinedSession | SidebandClientWebSocket:
    """Run one metering session in the background and hand it back once it joined the call, or its client if not.

    A refused session gets `wind_down` seconds to release its budget hold and parallel slot before it is stopped.
    One that is still on its way to the provider is stopped at once, so it cannot join and bill a call given up on.
    """
    client: Final = SidebandClientWebSocket(path)
    task: Final = asyncio.create_task(start(client, metered_seconds))
    _SIDEBAND_TASKS.add(task)
    task.add_done_callback(_SIDEBAND_TASKS.discard)
    task.add_done_callback(lambda _finished: client.settle(False))
    if await client.joined(timeout):
        return _JoinedSession(client=client, task=task)
    refused: Final = client.refused
    await client.close()
    finished, _ = await asyncio.wait({task}, timeout=wind_down if refused else 0)
    if not finished:
        _ = task.cancel()
    return client


async def _rejoined(
    path: str,
    start: SidebandSession,
    metered_seconds: float,
    delays: Sequence[float],
    own_refusals_left: int = _SIDEBAND_MAX_OWN_REFUSALS,
) -> _JoinedSession | None:
    """Try to rejoin the call after each delay, until one try joins, the provider says the call is gone, or none are left.

    A try the proxy refuses itself never asks the provider whether the call is still running, and a call that
    ended looks the same as one that dropped. So only `own_refusals_left` such tries are made.
    """
    if not delays or own_refusals_left <= 0:
        return None
    await asyncio.sleep(delays[0])
    attempt: Final = await _joined_session(
        path, start, metered_seconds, SIDEBAND_ATTACH_TIMEOUT_SECONDS, _SIDEBAND_WIND_DOWN_SECONDS
    )
    if isinstance(attempt, _JoinedSession):
        return attempt
    if attempt.call_gone:
        return None
    return await _rejoined(
        path, start, metered_seconds, delays[1:], own_refusals_left - (1 if attempt.refused_by_proxy else 0)
    )


async def _stay_joined(
    path: str,
    start: SidebandSession,
    joined: _JoinedSession,
    metered_seconds: float,
    rejoins_left: int,
    rejoin_delays: Sequence[float],
    stopped: asyncio.Event,
) -> None:
    """Rejoin the call each time its metering session drops, until the provider says the call is over or the
    sideband is `stopped`.

    The call runs between the caller and the provider, so a dropped sideband does not end it, and the proxy
    never ends it either. A provider that refuses the rejoin no longer has the call.

    A session is told the seconds the sessions before it billed, since a provider that bills by the second
    reports a running total for the whole call.
    """
    await _ended_or_left(joined, stopped)
    if stopped.is_set() or joined.client.session_ended or rejoins_left <= 0:
        return
    now_metered_seconds: Final = metered_seconds + joined.client.billed_seconds
    rejoined: Final = await _rejoined(path, start, now_metered_seconds, rejoin_delays)
    if rejoined is not None:
        await _stay_joined(path, start, rejoined, now_metered_seconds, rejoins_left - 1, rejoin_delays, stopped)


async def _ended_or_left(joined: _JoinedSession, stopped: asyncio.Event) -> None:
    """Wait for the session to end, leaving the call once `stopped` is set, so the session logs what it metered."""
    stopping: Final = asyncio.create_task(stopped.wait())
    _ = await asyncio.wait({joined.task, stopping}, return_when=asyncio.FIRST_COMPLETED)
    _ = stopping.cancel()
    if stopped.is_set():
        await joined.client.close()


def _not_joined(client: SidebandClientWebSocket) -> SidebandCallGone | SidebandRefusedByProxy | SidebandNotJoined:
    if client.call_gone:
        return SidebandCallGone()
    if client.refused_by_proxy:
        return SidebandRefusedByProxy()
    return SidebandNotJoined()


async def _unheld(supervisor: Coroutine[object, object, None], _stop: Callable[[], None]) -> None:
    await supervisor


async def join_sideband(
    path: str,
    start: SidebandSession,
    timeout: float = SIDEBAND_ATTACH_TIMEOUT_SECONDS,
    wind_down: float = _SIDEBAND_WIND_DOWN_SECONDS,
    rejoin_delays: Sequence[float] = _SIDEBAND_REJOIN_DELAYS_SECONDS,
    hold: SidebandHold = _unheld,
) -> SidebandJoin:
    """Meter a call from a session `start` opens on a sideband client, and say whether it joined the call.

    `start` also gets the seconds of the call earlier sessions billed, for a provider whose usage is a
    running total. A session reports its own on the client with `bill_seconds`.

    A call whose sideband did not join would run unmetered, so its creator refuses it. Once joined, the
    sideband is reopened when it drops while the call is still running, after each of `rejoin_delays` in turn.
    `hold` runs that supervision, so a caller can keep something, such as the call's claim, until it ends, and
    gets a function that makes the sideband leave the call.
    """
    joined: Final = await _joined_session(path, start, 0.0, timeout, wind_down)
    if not isinstance(joined, _JoinedSession):
        return _not_joined(joined)
    stopped: Final = asyncio.Event()
    supervisor: Final = asyncio.create_task(
        hold(_stay_joined(path, start, joined, 0.0, _SIDEBAND_MAX_REJOINS, rejoin_delays, stopped), stopped.set)
    )
    _SIDEBAND_SUPERVISORS.add(supervisor)
    supervisor.add_done_callback(_SIDEBAND_SUPERVISORS.discard)
    return SidebandJoined()
