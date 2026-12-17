"""
One wall-clock budget for a whole non-streaming request (``total_timeout``): the proxy opens it, as does
a sync SDK router call given the keyword, and the router reads it to refuse a retry backoff that cannot
finish in time. A request that turns out to stream or run in the background is not bounded: a body
``total_timeout`` refuses it, a header one (often set globally on a client) or the SDK keyword lets it go
unbounded.
"""

import asyncio
import contextlib
import math
import sys
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final, TypeVar

from litellm._logging import verbose_router_logger
from litellm.exceptions import BadRequestError

if sys.version_info >= (3, 11):
    from asyncio import Timeout as _Scope
    from asyncio import timeout_at as _timeout_at

    _ScopeTimeout: Final = TimeoutError

    def _expired(scope: _Scope) -> bool:
        return scope.expired()

    def _disarm(scope: _Scope) -> None:
        scope.reschedule(None)

    def _rearm(scope: _Scope, when: float) -> None:
        scope.reschedule(when)

else:
    from async_timeout import Timeout as _Scope
    from async_timeout import timeout_at as _timeout_at

    _ScopeTimeout: Final = asyncio.TimeoutError

    def _expired(scope: _Scope) -> bool:
        return scope.expired

    def _disarm(scope: _Scope) -> None:
        scope.reject()

    def _rearm(scope: _Scope, when: float) -> None:
        scope.update(when)


_T = TypeVar("_T")


async def within_deadline(deadline: float, step: Awaitable[_T]) -> _T:
    """``asyncio.wait_for`` up to a loop-time deadline, but always in the calling task, which 3.10 and 3.11's
    ``wait_for`` is not, so context variables the step sets, like a rate limiter's request stash, stay visible."""
    async with _timeout_at(deadline):
        return await step


TOTAL_TIMEOUT_HEADER: Final = "x-litellm-total-timeout"
TOTAL_TIMEOUT_FIELD: Final = "total_timeout"


@dataclass(frozen=True, slots=True)
class TotalTimeout:
    seconds: float
    from_body: bool


@dataclass(frozen=True, slots=True)
class InvalidTotalTimeout:
    message: str


def _positive_finite_seconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        seconds: Final = float(value)
    except (ValueError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def _total_timeout(value: object, *, from_body: bool) -> TotalTimeout | InvalidTotalTimeout:
    seconds: Final = _positive_finite_seconds(value)
    if seconds is None:
        name: Final = TOTAL_TIMEOUT_FIELD if from_body else TOTAL_TIMEOUT_HEADER
        return InvalidTotalTimeout(f"{name} must be a positive, finite number of seconds, got {value!r}")
    return TotalTimeout(seconds, from_body)


def total_timeout_from_request(
    header: str | None, body: Mapping[str, object]
) -> TotalTimeout | InvalidTotalTimeout | None:
    """The request's ``total_timeout``: the header wins over the body field."""
    if header is not None:
        return _total_timeout(header, from_body=False)
    if TOTAL_TIMEOUT_FIELD not in body:
        return None
    return _total_timeout(body[TOTAL_TIMEOUT_FIELD], from_body=True)


def bounded_by_total_timeout(call: Mapping[str, object]) -> bool:
    """Only a request that neither streams nor runs in the background can be bounded."""
    return call.get("stream") is not True and call.get("background") is not True


class TotalTimeoutNotApplicable(Exception):
    """A request bounded by a body ``total_timeout`` streams or runs in the background."""


class TotalTimeoutExpired(TimeoutError):
    """The request's ``total_timeout`` ran out."""


class TotalDeadline:
    __slots__ = ("_at", "_clock", "_holds", "_released", "_scope", "_scope_at", "from_body")

    def __init__(
        self, at: float, clock: Callable[[], float], scope: _Scope | None, scope_at: float, *, from_body: bool
    ) -> None:
        self._at: Final = at
        self._clock: Final = clock
        self._scope: Final = scope
        self._scope_at: Final = scope_at
        self._released: bool = False
        self._holds: int = 0
        self.from_body: Final = from_body

    def expired(self) -> bool:
        return self._clock() >= self._at if self._scope is None else _expired(self._scope)

    def allows_wait(self, seconds: float) -> bool:
        return self._released or self._clock() + seconds < self._at

    def remaining(self) -> float | None:
        return None if self._released else max(self._at - self._clock(), 0.0)

    @contextlib.contextmanager
    def held(self) -> Generator[None, None, None]:
        """Run the block without interrupting it; a deadline that passed meanwhile fires right after it."""
        if self._released or self._scope is None:
            yield
            return
        if self._holds == 0:
            _disarm(self._scope)
        self._holds += 1
        try:
            yield
        finally:
            self._holds -= 1
            if self._holds == 0 and not self._released:
                _rearm(self._scope, self._scope_at)

    def release(self) -> None:
        self._released = True
        if self._scope is not None and not _expired(self._scope):
            _disarm(self._scope)


_CURRENT: Final[ContextVar[TotalDeadline | None]] = ContextVar("total_deadline", default=None)


def current_total_deadline() -> TotalDeadline | None:
    return _CURRENT.get()


def async_total_deadline() -> TotalDeadline | None:
    """The deadline an async call runs under, never a sync call's, which an async call only sees by running inside a
    callback that sync call ran."""
    deadline: Final = _CURRENT.get()
    return None if deadline is None or deadline._scope is None else deadline  # pyright: ignore[reportPrivateUsage]  # same module


@contextlib.asynccontextmanager
async def total_timeout_held() -> AsyncGenerator[None, None]:
    deadline: Final = _CURRENT.get()
    if deadline is None:
        yield
        return
    with deadline.held():
        yield


def enforce_total_timeout_scope(call: Mapping[str, object]) -> None:
    """Raise ``TotalTimeoutNotApplicable`` for a body ``total_timeout`` on a streaming or background call,
    and stop bounding it for a header one."""
    deadline: Final = _CURRENT.get()
    if deadline is None or deadline._released or bounded_by_total_timeout(call):  # pyright: ignore[reportPrivateUsage]  # same module
        return
    if deadline.from_body:
        raise TotalTimeoutNotApplicable(
            "total_timeout applies only to non-streaming, non-background requests; drop it or the stream/background flag"
        )
    verbose_router_logger.debug("x-litellm-total-timeout ignored: the request streams or runs in the background")
    deadline.release()


@contextlib.asynccontextmanager
async def total_deadline(
    seconds: float, *, from_body: bool, clock: Callable[[], float] | None = None
) -> AsyncGenerator[TotalDeadline, None]:
    """Bound the block by ``seconds``: past it the block is cancelled and ``TotalTimeoutExpired`` raised,
    while a ``TimeoutError`` raised inside the block passes through as it was."""
    loop: Final = asyncio.get_running_loop()
    now: Final = clock if clock is not None else loop.time
    scope_at: Final = loop.time() + seconds
    scope: Final = _timeout_at(scope_at)
    deadline: Final = TotalDeadline(now() + seconds, now, scope, scope_at, from_body=from_body)
    try:
        async with scope:
            token: Final = _CURRENT.set(deadline)
            try:
                yield deadline
            finally:
                _CURRENT.reset(token)
    except _ScopeTimeout as error:
        if not deadline.expired():
            raise
        raise TotalTimeoutExpired(f"the request did not finish within its total_timeout of {seconds}s") from error


@contextlib.contextmanager
def under_total_deadline(deadline: TotalDeadline | None) -> Generator[None, None, None]:
    token: Final = _CURRENT.set(deadline)
    try:
        yield
    finally:
        _CURRENT.reset(token)


@contextlib.contextmanager
def sync_total_deadline(seconds: float, clock: Callable[[], float] = time.monotonic) -> Generator[None, None, None]:
    """Bound a sync block by ``seconds``. Nothing can interrupt a sync provider call, so the deadline only stops
    the block from starting a retry or fallback that cannot finish in time."""
    with under_total_deadline(TotalDeadline(clock() + seconds, clock, None, 0.0, from_body=True)):
        yield


@contextlib.contextmanager
def sync_total_timeout_keyword(
    request: Mapping[str, object], defaults: Mapping[str, object], clock: Callable[[], float]
) -> Generator[Mapping[str, object], None, None]:
    """Bound a sync SDK call by the ``total_timeout`` keyword its caller passed, and yield the request without it
    so it never reaches the provider. ``None``, and a call that streams or runs in the background by its own
    keywords or the router's ``defaults``, run unbounded."""
    if TOTAL_TIMEOUT_FIELD not in request:
        yield request
        return
    rest: Final = {name: value for name, value in request.items() if name != TOTAL_TIMEOUT_FIELD}
    value: Final = request[TOTAL_TIMEOUT_FIELD]
    if value is None:
        yield rest
        return
    match _total_timeout(value, from_body=True):
        case InvalidTotalTimeout(message=message):
            model: Final = request.get("model")
            raise BadRequestError(message, model if isinstance(model, str) else None, None)
        case TotalTimeout(seconds=seconds) if bounded_by_total_timeout({**defaults, **request}):
            with sync_total_deadline(seconds, clock):
                yield rest
        case TotalTimeout():
            yield rest


def _attempt_timeout(left: float) -> float:
    """Round up to a tenth of a second below one second and to whole seconds above it: the provider client cache
    keys on ``timeout``, so an exact cut would build a client and a connection per call."""
    return math.ceil(left * 10) / 10 if left < 1 else float(math.ceil(left))


def within_total_timeout(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    """A sync attempt's kwargs with its provider ``timeout`` cut to the time its total_timeout has left, rounded up,
    since nothing can interrupt a sync provider call, or ``None`` once no time is left. An ``httpx.Timeout`` keeps
    its own per-phase limits, and an attempt that streams or runs in the background keeps its own ``timeout``."""
    deadline: Final = _CURRENT.get()
    left: Final = None if deadline is None else deadline.remaining()
    if left is None:
        return kwargs
    if left <= 0:
        return None
    if not bounded_by_total_timeout(kwargs):
        return kwargs
    cut: Final = _attempt_timeout(left)
    configured: Final = kwargs.get("timeout")
    if configured is None:
        return {**kwargs, "timeout": cut}
    seconds: Final = _positive_finite_seconds(configured)
    return kwargs if seconds is None else {**kwargs, "timeout": min(seconds, cut)}
