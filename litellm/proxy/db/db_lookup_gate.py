import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import ClassVar, Final, TypeVar

from litellm.constants import (
    PROXY_DB_LOOKUP_DEADLINE_SECONDS,
    PROXY_DB_LOOKUP_MAX_CONCURRENCY,
    PROXY_DB_LOOKUP_STALL_WINDOW_SECONDS,
)

LookupT = TypeVar("LookupT")


class LoopBoundSemaphore:
    __slots__ = ("_loop", "_semaphore", "_value")

    def __init__(self, value: int) -> None:
        self._value: Final = value
        self._loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None

    def current(self) -> asyncio.Semaphore:
        loop: Final = asyncio.get_running_loop()
        if self._semaphore is None or self._loop is not loop:
            self._semaphore = asyncio.Semaphore(self._value)
            self._loop = loop
        return self._semaphore


class DBLookupDeadlineExceeded(asyncio.TimeoutError):
    _message: ClassVar[str] = "{lookup} lookup did not answer within {deadline_seconds:g}s"

    def __init__(self, lookup: str, deadline_seconds: float) -> None:
        super().__init__(self._message.format(lookup=lookup, deadline_seconds=deadline_seconds))
        self.lookup: Final = lookup
        self.deadline_seconds: Final = deadline_seconds


class DBLookupRefusedDuringStall(DBLookupDeadlineExceeded):
    _message: ClassVar[str] = (
        "{lookup} lookup was not started: an earlier lookup did not answer, "
        "and 1 lookup at a time tries the database again"
    )


class DBLookupStallTracker:
    __slots__ = ("_clock", "_last_hit", "_last_no_answer", "_turn", "_window_seconds")

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        window_seconds: float = PROXY_DB_LOOKUP_STALL_WINDOW_SECONDS,
    ) -> None:
        self._clock: Final = clock
        self._window_seconds: Final = window_seconds
        self._last_hit: float | None = None
        self._last_no_answer: float | None = None
        self._turn: object | None = None

    def record_hit(self) -> None:
        now: Final = self._clock()
        self._last_hit = now
        self._last_no_answer = now

    def record_answer(self) -> None:
        self._last_no_answer = None

    def clear(self) -> None:
        self._last_hit = None
        self._last_no_answer = None
        self._turn = None

    def stalled_within(self, window_seconds: float) -> bool:
        if self._last_hit is None:
            return False
        return self._clock() - self._last_hit < window_seconds

    def admit(self, call: object) -> bool:
        if self._last_no_answer is None:
            return True
        if self._turn is not None:
            return False
        if self._clock() - self._last_no_answer < self._window_seconds:
            self._turn = call
        return True

    def release(self, call: object) -> None:
        if self._turn is not call:
            return
        self._turn = None
        if self._last_no_answer is not None:
            self._last_no_answer = self._clock()


db_lookup_gate: Final = LoopBoundSemaphore(PROXY_DB_LOOKUP_MAX_CONCURRENCY)
db_lookup_stall_tracker: Final = DBLookupStallTracker()


def _consume_abandoned_lookup(task: asyncio.Future[LookupT]) -> None:
    if not task.cancelled():
        task.exception()


async def bounded_db_lookup(
    lookup: Awaitable[LookupT],
    *,
    name: str,
    deadline_seconds: float | None = None,
    tracker: DBLookupStallTracker = db_lookup_stall_tracker,
) -> LookupT:
    timeout: Final = PROXY_DB_LOOKUP_DEADLINE_SECONDS if deadline_seconds is None else deadline_seconds
    call: Final = object()
    if not tracker.admit(call):
        if asyncio.iscoroutine(lookup):
            lookup.close()
        raise DBLookupRefusedDuringStall(name, timeout)
    try:
        task: Final = asyncio.ensure_future(lookup)
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout)
        except asyncio.CancelledError:
            task.cancel()
            raise
        if task not in done:
            task.cancel()
            task.add_done_callback(_consume_abandoned_lookup)
            tracker.record_hit()
            raise DBLookupDeadlineExceeded(name, timeout)
        try:
            result: Final = task.result()
        except DBLookupDeadlineExceeded:
            raise
        except asyncio.TimeoutError as e:
            tracker.record_hit()
            raise DBLookupDeadlineExceeded(name, timeout) from e
        tracker.record_answer()
        return result
    finally:
        tracker.release(call)
