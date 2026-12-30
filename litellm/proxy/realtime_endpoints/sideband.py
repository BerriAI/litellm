"""Proxy-owned sideband connections for WebRTC voice sessions.

WebRTC audio and events go from the caller to the provider without passing through the proxy,
so the proxy opens its own sideband WebSocket to the same session and meters it through the
WebSocket session route, with a client that never speaks.
"""

import asyncio
import contextlib
import json
import logging
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol, TypeAlias, TypeVar

from starlette.datastructures import URL, Headers
from starlette.websockets import WebSocketDisconnect

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping, json_loaded
from litellm.litellm_core_utils.realtime_errors import refused_handshake_status

SIDEBAND_ATTACH_TIMEOUT_SECONDS: Final = 10.0
_SIDEBAND_WIND_DOWN_SECONDS: Final = 5.0
_SIDEBAND_REJOIN_DELAYS_SECONDS: Final = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0)
_RETRYABLE_REFUSALS: Final = frozenset({408, 429})
_CALL_ENDED_STATUS: Final = 404
_SIDEBAND_MAX_REJOINS: Final = 10
_SIDEBAND_MAX_OWN_REFUSALS: Final = 3
SIDEBAND_CLAIM_TTL_SECONDS: Final = 15
SIDEBAND_CLAIM_RENEW_SECONDS: Final = 5.0
SIDEBAND_CLAIM_WAIT_SECONDS: Final = 1.0
SIDEBAND_CLAIM_JOINING_POLL_SECONDS: Final = 0.5
SIDEBAND_CLAIM_JOINING_WAIT_SECONDS: Final = 30.0
_SIDEBAND_CLAIM_KEY_PREFIX: Final = "realtime_call_sideband:"
_SIDEBAND_CLAIMS_TARGET: Final = "realtime_call_claims"
_MODEL_QUESTION_EVENT_ID: Final = "litellm_sideband_model_question"
_UNNAMED_REFUSAL_GRACE_SECONDS: Final = 3.0

_SIDEBAND_TASKS: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: holds each task until it finishes
_SIDEBAND_SUPERVISORS: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: holds each task until it finishes
_CLAIM_STEPS: Final[set[object]] = set()  # mutable-ok: holds each claim step until the store answers it

_Answer = TypeVar("_Answer")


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


def _proxy_refusal(data: str) -> str | None:
    """Why the proxy turned the session away before asking the provider, when the frame is the route's notice of it."""
    error: Final = as_str_mapping(_event(data).get("error"))
    if error is None or error.get("code") != SESSION_NOT_ADMITTED_CODE:
        return None
    message: Final = error.get("message")
    return message if isinstance(message, str) else ""


def _is_session_event(data: str) -> bool:
    """Whether the frame shows the relay to the provider started. An error does not, since the route's notice that it
    could not join is one, and the close that follows it settles the session."""
    return _event_type(data) != "error"


RawHeaders: TypeAlias = tuple[tuple[bytes, bytes], ...]


def _error_message(text: str) -> str:
    """The message an error frame carries, or the text as it is when it is no error frame, such as a close reason."""
    error: Final = as_str_mapping(_event(text).get("error"))
    message: Final = None if error is None else error.get("message")
    return message if isinstance(message, str) else text


@dataclass(frozen=True, slots=True)
class _Settlement:
    joined: bool
    reason: str


def _no_other_name(_model: str) -> bool:
    return False


@dataclass(frozen=True, slots=True)
class ExpectedCallModel:
    """The model a call has to run for its sideband to meter it, which `also_named` says another name is."""

    name: str
    is_translation: bool
    also_named: Callable[[str], bool] = _no_other_name

    def runs(self, model: str | None) -> bool:
        return model is not None and (model == self.name or self.also_named(model))

    @property
    def question(self) -> str:
        """A `session.update` that changes nothing, which the call answers with a `session.updated` naming its
        model. A translation session refuses a session type, and the error it answers with carries the
        question's `event_id`, which tells it from the errors of the call's own events."""
        session: Final[Mapping[str, str]] = {} if self.is_translation else {"type": "realtime"}
        return json.dumps({"type": "session.update", "event_id": _MODEL_QUESTION_EVENT_ID, "session": session})


_UNMETERED_CALL_REASON: Final = (
    "The proxy left this call without metering it, since the call runs another model or session type than the "
    "deployment it was attached with"
)
_UNNAMED_MODEL_REASON: Final = (
    "The proxy left this call without metering it, since the call did not say which model it runs before the proxy "
    "gave up waiting or the call ended"
)


class SidebandClientWebSocket:
    """Stands in for the caller's socket on a session the proxy only listens to, sending it at most one
    `question`, and only once the relay to the provider started."""

    def __init__(self, path: str, headers: RawHeaders = (), expected_model: ExpectedCallModel | None = None) -> None:
        self.scope: Final[Mapping[str, object]] = {"type": "websocket", "path": path, "headers": headers}
        self.headers: Final = Headers(raw=list(headers))
        self.url: Final = URL(path)
        self._expected_model: Final = expected_model
        self._question: Final = None if expected_model is None else expected_model.question
        self._asked: Final = asyncio.Event()
        self._answered: Final = asyncio.Event()
        self._question_refused: Final = asyncio.Event()
        self._unnamed_refusal: Final = asyncio.Event()
        self._models: Final[list[str]] = []  # mutable-ok: written once, when the call first names its model
        self._verdicts: Final[list[bool]] = []  # mutable-ok: written once, by the call's answer or the sideband leaving
        self._closed: Final = asyncio.Event()
        self._settled: Final = asyncio.Event()
        self._settlement: Final[list[_Settlement]] = []  # mutable-ok: written once, by the first frame or the close
        self._early_errors: Final[list[str]] = []  # mutable-ok: written for each error frame before the session settles
        self._ended: Final = asyncio.Event()
        self._gone: Final = asyncio.Event()
        self._proxy_refusals: Final[list[str]] = []  # mutable-ok: written when the proxy turns the session away
        self._billed: Final[list[float]] = []  # mutable-ok: written once, when the session reports what it billed

    @property
    def call_gone(self) -> bool:
        """Whether the provider refused this session in a way that trying again cannot change."""
        return self._gone.is_set()

    @property
    def refused_by_proxy(self) -> bool:
        """Whether the proxy turned this session away itself, as it does for a key at its rate limit or over budget."""
        return bool(self._proxy_refusals)

    @property
    def proxy_refusal(self) -> str | None:
        """Why the proxy turned this session away, as it told the session."""
        return self._proxy_refusals[0] if self._proxy_refusals and self._proxy_refusals[0] else None

    @property
    def unmetered_reason(self) -> Exception | None:
        """Why the sideband leaves the call without metering it, so its session logs a refusal instead of a call,
        as it does whenever the call runs another model than expected or ended before it said which."""
        if self._expected_model is None or self.runs_expected_model:
            return None
        reason: Final = (
            _UNNAMED_MODEL_REASON if self.call_model is None and not self.question_refused else _UNMETERED_CALL_REASON
        )
        return BadRequestError(reason, model=self._expected_model.name, llm_provider=None)

    @property
    def runs_expected_model(self) -> bool:
        """Whether the call named the expected model, decided once when it answered, so a later change to which
        names count as that model, or an answer after the sideband left, never changes it."""
        return bool(self._verdicts) and self._verdicts[0]

    def leave_unmetered(self) -> None:
        self._decide(meters=False)

    def _decide(self, *, meters: bool) -> None:
        if not self._verdicts:
            self._verdicts.append(meters)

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

    @property
    def call_model(self) -> str | None:
        """The model the call said it runs, in the first `session.updated` it sent this session."""
        return self._models[0] if self._models else None

    @property
    def question_refused(self) -> bool:
        """Whether the call answered the question with an error, as a call of another session type does."""
        return self._question_refused.is_set()

    async def model_answered(self, refusal_grace: float) -> None:
        """Wait until the call named its model or refused the question, taking an `invalid_parameter` error that names
        no event as its refusal once the call names no model within `refusal_grace` of it, as a transcription call's
        refusal does."""
        answered: Final = asyncio.create_task(self._answered.wait())
        unnamed_refusal: Final = asyncio.create_task(self._unnamed_refusal.wait())
        try:
            _ = await asyncio.wait({answered, unnamed_refusal}, return_when=asyncio.FIRST_COMPLETED)
            _ = await asyncio.wait({answered}, timeout=refusal_grace)
            if not self._answered.is_set():
                self._question_refused.set()
        finally:
            _ = answered.cancel()
            _ = unnamed_refusal.cancel()

    async def session_ends(self) -> None:
        await self._ended.wait()

    def settle(self, joined: bool, reason: str = "") -> None:
        if not self._settled.is_set():
            refusal: Final = self._early_errors[-1] if self._early_errors else reason
            self._settlement.append(_Settlement(joined=joined, reason=refusal))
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
        self.settle(not self._closed.is_set())
        if self._question is not None and not self._asked.is_set() and not self._closed.is_set():
            self._asked.set()
            return self._question
        await self._closed.wait()
        raise WebSocketDisconnect(code=1000)

    async def send_text(self, data: str) -> None:
        if _event_type(data) == "session.closed":
            self._ended.set()
        if _says_call_is_gone(data):
            self._gone.set()
        refusal: Final = _proxy_refusal(data)
        if refusal is not None:
            self._proxy_refusals.append(refusal)
        if _is_session_event(data):
            self.settle(True)
        elif not self._settled.is_set():
            self._early_errors.append(data)
        self._note_answer(data)

    def _note_answer(self, data: str) -> None:
        if self._question is None or self._answered.is_set():
            return
        match _event(data):
            case {"type": "session.updated", "session": {"model": str() as model}}:
                self._models.append(model)
                self._decide(meters=self._expected_model is not None and self._expected_model.runs(model))
                self._answered.set()
            case {"type": "error", "error": {"event_id": str() as event_id}} if event_id == _MODEL_QUESTION_EVENT_ID:
                self._question_refused.set()
                self._decide(meters=False)
                self._answered.set()
            case {"type": "error", "error": {"code": "invalid_parameter", "event_id": None}} if self._asked.is_set():
                self._unnamed_refusal.set()
            case _:
                pass

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self._closed.set()
        self.settle(False, reason or f"closed with code {code}")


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
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class SidebandNotJoined:
    pass


@dataclass(frozen=True, slots=True)
class SidebandRunsOtherModel:
    """The call runs `model` instead of the one it was joined to meter, or never said which one when None."""

    model: str | None


@dataclass(frozen=True, slots=True)
class SidebandRunsOtherKind:
    """The call refused the question its sideband asked, since it runs another session type than the one the
    sideband was joined to meter."""


SidebandJoin: TypeAlias = (
    SidebandJoined
    | SidebandCallGone
    | SidebandRefusedByProxy
    | SidebandNotJoined
    | SidebandRunsOtherModel
    | SidebandRunsOtherKind
)


CallSidebandStart: TypeAlias = SidebandJoin | SidebandAlreadyAttached | SidebandClaimsUnreachable


@dataclass(frozen=True, slots=True)
class SidebandClaimHolder:
    claimant: str
    joined: bool


class SidebandClaimStore(Protocol):
    """`hold` takes the claim for `claimant` unless another holds it, keeps it `ttl_seconds` more when
    `claimant` holds it, marks it joined once `joined`, and says who holds it and whether that one joined the
    call. `release` drops the claim when `claimant` still holds it."""

    async def hold(self, key: str, claimant: str, ttl_seconds: int, joined: bool) -> SidebandClaimHolder: ...

    async def release(self, key: str, claimant: str) -> object: ...


_HOLD_CLAIM: Final = """
local holder = redis.call('hget', KEYS[1], 'claimant')
if holder and holder ~= ARGV[1] then
  return {holder, redis.call('hget', KEYS[1], 'joined') or '0'}
end
redis.call('hset', KEYS[1], 'claimant', ARGV[1])
if ARGV[3] == '1' then
  redis.call('hset', KEYS[1], 'joined', '1')
end
redis.call('expire', KEYS[1], ARGV[2])
return {ARGV[1], redis.call('hget', KEYS[1], 'joined') or '0'}
"""
_RELEASE_CLAIM: Final = """
if redis.call('hget', KEYS[1], 'claimant') == ARGV[1] then
  return redis.call('del', KEYS[1])
end
return 0
"""

RedisScript: TypeAlias = Callable[[Sequence[str], Sequence[str | int]], Awaitable[object]]


class RedisScripts(Protocol):
    def async_register_script(self, script: str) -> RedisScript: ...


@dataclass(frozen=True, slots=True)
class RedisSidebandClaimStore:
    """Holds and releases a claim in one Redis step each, so a claim that lapsed and went to another sideband
    between a read and a write is never overwritten or dropped."""

    redis: RedisScripts

    async def hold(self, key: str, claimant: str, ttl_seconds: int, joined: bool) -> SidebandClaimHolder:
        answer: Final = await self.redis.async_register_script(_HOLD_CLAIM)(
            (key,), (claimant, ttl_seconds, int(joined))
        )
        match answer:
            case [bytes() | str() as holder, bytes() | str() as holder_joined]:
                return SidebandClaimHolder(claimant=_decoded(holder), joined=_decoded(holder_joined) == "1")
            case _:
                raise ValueError(f"The claim script answered {answer!r}")

    async def release(self, key: str, claimant: str) -> object:
        return await self.redis.async_register_script(_RELEASE_CLAIM)((key,), (claimant,))


def _decoded(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else value


@dataclass(frozen=True, slots=True)
class SidebandClaim:
    key: str
    claimant: str


@dataclass(frozen=True, slots=True)
class _HolderJoining:
    pass


class SidebandClaims:
    """Lets one sideband meter a call across the proxy's workers.

    A claim is taken in the shared store when there is one, and in this worker when there is none. While the
    shared store is unreachable a claim is refused, or taken in this worker when `fall_back_here` asks for that.
    The shared claim lapses after `SIDEBAND_CLAIM_TTL_SECONDS` unless its sideband renews it, so a worker that
    stops mid-call frees the call for a new attach. A renewal takes back a claim the store lost, and stops its
    sideband once another sideband holds the claim, so a call that lost its claim is metered once again. A store
    that takes longer than `claim_wait` seconds to answer counts as unreachable, while its step runs on until the
    store answers, so Redis's circuit breaker judges Redis on that answer, and a claim such a late step takes
    after this worker let it go is released again. A claim held by a sideband that
    is still joining its call is waited on for up to `SIDEBAND_CLAIM_JOINING_WAIT_SECONDS` and taken once that
    sideband gives up, so an attach is refused only for a call another sideband meters.
    """

    def __init__(
        self,
        shared_store: Callable[[], SidebandClaimStore | None],
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        claim_wait: float = SIDEBAND_CLAIM_WAIT_SECONDS,
    ) -> None:
        self._shared_store: Final = shared_store
        self._sleep: Final = sleep
        self._claim_wait: Final = claim_wait
        self._here: Final[dict[str, SidebandClaimHolder]] = {}  # mutable-ok: this worker's claims until released

    async def claim(
        self, call_id: str, *, fall_back_here: bool
    ) -> SidebandClaim | SidebandAlreadyAttached | SidebandClaimsUnreachable:
        claim: Final = SidebandClaim(key=f"{_SIDEBAND_CLAIM_KEY_PREFIX}{call_id}", claimant=uuid.uuid4().hex)
        return await self._claimed(
            claim,
            fall_back_here=fall_back_here,
            polls_left=int(SIDEBAND_CLAIM_JOINING_WAIT_SECONDS / SIDEBAND_CLAIM_JOINING_POLL_SECONDS),
        )

    async def _claimed(
        self, claim: SidebandClaim, *, fall_back_here: bool, polls_left: int
    ) -> SidebandClaim | SidebandAlreadyAttached | SidebandClaimsUnreachable:
        taken: Final = await self._taken(claim, fall_back_here=fall_back_here)
        if not isinstance(taken, _HolderJoining):
            return taken
        if polls_left <= 0:
            return SidebandAlreadyAttached()
        await self._sleep(SIDEBAND_CLAIM_JOINING_POLL_SECONDS)
        return await self._claimed(claim, fall_back_here=fall_back_here, polls_left=polls_left - 1)

    async def _taken(
        self, claim: SidebandClaim, *, fall_back_here: bool
    ) -> SidebandClaim | SidebandAlreadyAttached | SidebandClaimsUnreachable | _HolderJoining:
        here: Final = self._here.get(claim.key)
        if here is not None:
            return SidebandAlreadyAttached() if here.joined else _HolderJoining()
        self._here[claim.key] = SidebandClaimHolder(claimant=claim.claimant, joined=False)
        try:
            holder: Final = await self._held_by(claim, joined=False)
        except asyncio.CancelledError:
            await self.release(claim)
            raise
        if holder is None and fall_back_here:
            return claim
        if holder is not None and holder.claimant == claim.claimant:
            return claim
        self._forget_here(claim)
        if holder is None:
            return SidebandClaimsUnreachable()
        return SidebandAlreadyAttached() if holder.joined else _HolderJoining()

    def held_while(
        self, claim: SidebandClaim, running: Coroutine[object, object, None], stop: Callable[[], None]
    ) -> Coroutine[object, object, None]:
        """Hand the claim to the sideband `running` meters at once: renew it while `running` runs, `stop` it once
        another sideband holds the claim, and release the claim once it ends."""
        if self._holds_here(claim):
            self._here[claim.key] = SidebandClaimHolder(claimant=claim.claimant, joined=True)
        return self._held_while(claim, running, stop)

    async def _held_while(
        self, claim: SidebandClaim, running: Coroutine[object, object, None], stop: Callable[[], None]
    ) -> None:
        try:
            async with self.renewed(claim, stop, joined=True):
                await running
        finally:
            await self.release(claim)

    @contextlib.asynccontextmanager
    async def renewed(
        self, claim: SidebandClaim, stop: Callable[[], None], *, joined: bool
    ) -> AsyncGenerator[None, None]:
        """Renew the claim until the block ends, and call `stop` once another sideband holds the claim. A claim
        renewed as `joined` is marked joined at once, so an attach waiting on it learns the call is metered."""
        renewal: Final = asyncio.create_task(self._renewed(claim, stop, joined))
        try:
            yield
        finally:
            _ = renewal.cancel()
            _ = await asyncio.wait({renewal})

    @with_service_target(_SIDEBAND_CLAIMS_TARGET)
    async def release(self, claim: SidebandClaim) -> None:
        self._forget_here(claim)
        store: Final = self._shared_store()
        if store is None:
            return
        try:
            _ = await _answered_within(self._claim_wait, store.release(claim.key, claim.claimant))
        except Exception as e:  # noqa: BLE001  # a claim left behind lapses once nobody renews it
            verbose_proxy_logger.warning("Realtime sideband: releasing a shared call claim failed: %s", e)

    async def release_unless_joined(self, claim: SidebandClaim) -> None:
        """Release the claim unless a sideband joined its call under it, which releases the claim once it ends."""
        if self._here.get(claim.key) != SidebandClaimHolder(claimant=claim.claimant, joined=True):
            await self.release(claim)

    def _holds_here(self, claim: SidebandClaim) -> bool:
        here: Final = self._here.get(claim.key)
        return here is not None and here.claimant == claim.claimant

    def _forget_here(self, claim: SidebandClaim) -> None:
        if self._holds_here(claim):
            del self._here[claim.key]

    @with_service_target(_SIDEBAND_CLAIMS_TARGET)
    async def _held_by(self, claim: SidebandClaim, joined: bool) -> SidebandClaimHolder | None:
        """Who holds the claim in the shared store once this sideband took or kept it, or None when the store
        could not say."""
        store: Final = self._shared_store()
        if store is None:
            return SidebandClaimHolder(claimant=claim.claimant, joined=joined)
        try:
            return await _answered_within(self._claim_wait, self._hold(store, claim, joined))
        except Exception as e:  # noqa: BLE001  # an unreachable store is an answer the caller decides on
            verbose_proxy_logger.warning("Realtime sideband: the shared call claim store is unreachable: %s", e)
            return None

    async def _hold(self, store: SidebandClaimStore, claim: SidebandClaim, joined: bool) -> SidebandClaimHolder:
        holder: Final = await store.hold(claim.key, claim.claimant, SIDEBAND_CLAIM_TTL_SECONDS, joined)
        if not self._holds_here(claim):
            _ = await store.release(claim.key, claim.claimant)
        return holder

    async def _renewed(self, claim: SidebandClaim, stop: Callable[[], None], joined: bool) -> None:
        if joined and not await self._renew(claim, joined):
            return self._lost(claim, stop)
        while True:
            await self._sleep(SIDEBAND_CLAIM_RENEW_SECONDS)
            if not await self._renew(claim, joined):
                return self._lost(claim, stop)

    def _lost(self, claim: SidebandClaim, stop: Callable[[], None]) -> None:
        verbose_proxy_logger.warning("Realtime sideband: another sideband meters %s, so this one stops", claim.key)
        stop()

    async def _renew(self, claim: SidebandClaim, joined: bool) -> bool:
        """Whether the sideband still holds its claim after renewing it, or taking it back when the store lost it.
        A store that could not say leaves the claim to the next renewal."""
        holder: Final = await self._held_by(claim, joined)
        return holder is None or holder.claimant == claim.claimant


async def _answered_within(seconds: float, step: Coroutine[object, object, _Answer]) -> _Answer:
    running: Final = asyncio.ensure_future(step)
    _CLAIM_STEPS.add(running)
    running.add_done_callback(_CLAIM_STEPS.discard)
    return await asyncio.wait_for(asyncio.shield(running), seconds)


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


@dataclass(frozen=True, slots=True)
class _SidebandTarget:
    path: str
    headers: RawHeaders


async def _joined_session(
    target: _SidebandTarget,
    start: SidebandSession,
    metered_seconds: float,
    timeout: float,
    wind_down: float,
    expected_model: ExpectedCallModel | None = None,
) -> _JoinedSession | SidebandClientWebSocket:
    """Run one metering session in the background and hand it back once it joined the call, or its client if not.

    A refused session gets `wind_down` seconds to release its budget hold and parallel slot before it is stopped.
    One that is still on its way to the provider is stopped at once, so it cannot join and bill a call given up on,
    and so is one whose caller stopped waiting for it.
    """
    client: Final = SidebandClientWebSocket(target.path, target.headers, expected_model)
    task: Final = asyncio.create_task(start(client, metered_seconds))
    _SIDEBAND_TASKS.add(task)
    task.add_done_callback(_SIDEBAND_TASKS.discard)
    task.add_done_callback(lambda _finished: client.settle(False, "the session ended before it started"))
    try:
        if await client.joined(timeout):
            return _JoinedSession(client=client, task=task)
        refused: Final = client.refused
        await client.close(reason=f"the session did not start within {timeout:g}s")
        finished, _ = await asyncio.wait({task}, timeout=wind_down if refused else 0)
    except asyncio.CancelledError:
        await _stopped(task, wind_down)
        raise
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
    target: _SidebandTarget,
    start: SidebandSession,
    metered_seconds: float,
    delays: Sequence[float],
    stopped: asyncio.Event,
    own_refusals_left: int = _SIDEBAND_MAX_OWN_REFUSALS,
    last_refusal: str = "no rejoin was tried",
) -> _JoinedSession | _GaveUp | _TurnedAway | _CallGone | None:
    """Try to rejoin the call after each delay, until one try joins, the provider says the call is gone, the
    sideband is `stopped`, which answers None, or none are left.

    A try the proxy refuses itself never asks the provider whether the call is still running, and a call that ended
    looks the same as one that dropped. So only `own_refusals_left` such tries are made, and running out of them
    leaves it unknown whether the call ended.
    """
    if own_refusals_left <= 0:
        return _TurnedAway(last_refusal=last_refusal)
    if not delays:
        return _GaveUp(last_refusal=last_refusal)
    if await _stopped_within(delays[0], stopped):
        return None
    attempt: Final = await _joined_session(
        target, start, metered_seconds, SIDEBAND_ATTACH_TIMEOUT_SECONDS, _SIDEBAND_WIND_DOWN_SECONDS
    )
    if isinstance(attempt, _JoinedSession):
        return attempt
    if attempt.call_gone:
        return _CallGone(refusal=attempt.refusal or "")
    return await _rejoined(
        target,
        start,
        metered_seconds,
        delays[1:],
        stopped,
        own_refusals_left - (1 if attempt.refused_by_proxy else 0),
        attempt.refusal or last_refusal,
    )


def _log_gave_up(call_id: str, path: str, why: str, level: int = logging.WARNING) -> None:
    verbose_proxy_logger.log(
        level,
        "The proxy's sideband stopped rejoining %s on %s, so the call is not metered if it is still running: %s",
        call_id,
        path,
        why,
    )


async def _stopped_within(seconds: float, stopped: asyncio.Event) -> bool:
    with contextlib.suppress(asyncio.TimeoutError):
        _ = await asyncio.wait_for(stopped.wait(), seconds)
    return stopped.is_set()


async def _stay_joined(
    target: _SidebandTarget,
    call_id: str,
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
    never ends it either. A provider that answers a rejoin with 404 no longer has the call, which is how calls end,
    so that refusal stops the rejoins quietly. A stop the proxy makes without asking the provider, at its own limits
    or after its last rejoin, is logged at info, since a call that just ended looks the same.

    A session is told the seconds the sessions before it billed, since a provider that bills by the second
    reports a running total for the whole call.
    """
    await _ended_or_left(joined, stopped)
    if stopped.is_set() or joined.client.session_ended:
        return
    if rejoins_left <= 0:
        _log_gave_up(call_id, target.path, f"it dropped again after {_SIDEBAND_MAX_REJOINS} rejoins", logging.INFO)
        return
    now_metered_seconds: Final = metered_seconds + joined.client.billed_seconds
    match await _rejoined(target, start, now_metered_seconds, rejoin_delays, stopped):
        case _JoinedSession() as rejoined:
            await _stay_joined(
                target, call_id, start, rejoined, now_metered_seconds, rejoins_left - 1, rejoin_delays, stopped
            )
        case _GaveUp(last_refusal=last_refusal):
            _log_gave_up(call_id, target.path, last_refusal)
        case _TurnedAway(last_refusal=last_refusal):
            verbose_proxy_logger.info(
                "The proxy's own limits turned away the sideband's rejoins of %s on %s, "
                "so the call has either ended or is running unmetered: %s",
                call_id,
                target.path,
                last_refusal,
            )
        case _CallGone(refusal=refusal) if refused_handshake_status(refusal) != _CALL_ENDED_STATUS:
            _log_gave_up(call_id, target.path, refusal)
        case _CallGone() | None:
            return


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
        return SidebandRefusedByProxy(reason=client.proxy_refusal)
    return SidebandNotJoined()


async def _unheld(supervisor: Coroutine[object, object, None], _stop: Callable[[], None]) -> None:
    await supervisor


async def _call_model(joined: _JoinedSession, timeout: float, refusal_grace: float) -> str | None:
    answered: Final = asyncio.create_task(joined.client.model_answered(refusal_grace))
    try:
        _ = await asyncio.wait({answered, joined.task}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
    finally:
        _ = answered.cancel()
    return joined.client.call_model


async def _stopped(task: asyncio.Task[None], wind_down: float) -> None:
    _ = task.cancel()
    _ = await asyncio.wait({task}, timeout=wind_down)


async def _left(joined: _JoinedSession, wind_down: float) -> None:
    await joined.client.close()
    finished, _ = await asyncio.wait({joined.task}, timeout=wind_down)
    if not finished:
        _ = joined.task.cancel()


async def join_sideband(
    path: str,
    call_id: str,
    start: SidebandSession,
    timeout: float = SIDEBAND_ATTACH_TIMEOUT_SECONDS,
    wind_down: float = _SIDEBAND_WIND_DOWN_SECONDS,
    rejoin_delays: Sequence[float] = _SIDEBAND_REJOIN_DELAYS_SECONDS,
    hold: SidebandHold = _unheld,
    headers: RawHeaders = (),
    expected_model: ExpectedCallModel | None = None,
    refusal_grace: float = _UNNAMED_REFUSAL_GRACE_SECONDS,
) -> SidebandJoin:
    """Meter a call from a session `start` opens on a sideband client, and say whether it joined the call.

    `start` also gets the seconds of the call earlier sessions billed, for a provider whose usage is a
    running total. A session reports its own on the client with `bill_seconds`.

    A call whose sideband did not join would run unmetered, so its creator refuses it. Once joined, the
    sideband is reopened when it drops while the call is still running, after each of `rejoin_delays` in turn.
    `hold` runs that supervision, so a caller can keep something, such as the call's claim, until it ends, and
    gets a function that makes the sideband leave the call.

    Each session sees `headers` as the headers of its request. With an `expected_model`, the sideband asks the
    call which model it runs once it joined, and leaves a call that runs another one or never says. An
    `invalid_parameter` error that names no event counts as the call refusing the question once `refusal_grace`
    passes without its model.
    """
    target: Final = _SidebandTarget(path=path, headers=headers)
    joined: Final = await _joined_session(target, start, 0.0, timeout, wind_down, expected_model)
    if not isinstance(joined, _JoinedSession):
        verbose_proxy_logger.warning(
            "The proxy's sideband could not join %s on %s to meter it: %s", call_id, path, joined.refusal
        )
        return _not_joined(joined)
    if expected_model is not None:
        try:
            model: Final = await _call_model(joined, timeout, refusal_grace)
        except asyncio.CancelledError:
            await _stopped(joined.task, wind_down)
            raise
        if not joined.client.runs_expected_model:
            joined.client.leave_unmetered()
            await _left(joined, wind_down)
            return SidebandRunsOtherKind() if joined.client.question_refused else SidebandRunsOtherModel(model=model)
    stopped: Final = asyncio.Event()
    supervisor: Final = asyncio.create_task(
        hold(
            _stay_joined(target, call_id, start, joined, 0.0, _SIDEBAND_MAX_REJOINS, rejoin_delays, stopped),
            stopped.set,
        )
    )
    _SIDEBAND_SUPERVISORS.add(supervisor)
    supervisor.add_done_callback(_SIDEBAND_SUPERVISORS.discard)
    return SidebandJoined()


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
