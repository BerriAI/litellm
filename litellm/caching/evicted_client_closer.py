"""
Deferred close of HTTP/SDK clients that the LLM client cache has evicted.

Eviction only drops the cache's reference to a client. Every OpenAI/Azure SDK
client is a reference cycle (each resource namespace holds the client back), so
an evicted client and its pooled TCP connections survive until a generational
collection runs, which under load is thousands of requests later.

Closing at eviction time is not an option: a request that was handed the client
just before it was evicted is still using it, and closing it underneath that
request raises ``RuntimeError: Cannot send a request, as the client has been
closed.``

So an evicted client is closed once two conditions hold. A grace window must
have passed since its eviction, which covers a request that holds the client
but is momentarily not on the wire, and the client must report no connection in
flight. The second condition is what keeps the first honest: a request may run
for ``litellm.request_timeout`` seconds, 6000 by default, and a streaming
response is bounded only by how long the upstream keeps sending, so no deadline
on its own can promise that a request has finished.

Only clients litellm itself created are closed; a client the caller supplied is
left alone because litellm does not own its lifecycle.

A client that closes synchronously is closed from wherever the cache is next
used. One whose close is a coroutine needs the event loop it was evicted on, so
it waits for a call from that loop rather than having work scheduled onto a loop
it does not belong to. Queued clients are therefore bucketed by what it takes to
close them, and each bucket is ordered by deadline, so a reap walks the entries
that are due rather than the whole queue.

A bucket whose loop has closed or been collected is dropped, since nothing can
await its closes any more, and its clients are left to the collector, as they are
when the queue is full.

The queue holds its clients weakly, so waiting out a grace window never keeps
alive anything the collector would have reclaimed first. The exception is a client
its owner marks ``keep_until_closed``: one that is freed as soon as its owner drops
it, without closing itself, such as redis-py's async clients. Held weakly, such a
client is gone before its grace window ends and is never closed, so the queue holds
it until it is closed. Such a client also holds its loop alive, so a loop dropped
without being closed never reads as collected. Once a held close is a further grace
window overdue on a loop that is not running, the queue holds it weakly again.
"""

import asyncio
import contextlib
import inspect
import itertools
import threading
import time
import weakref
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, replace
from typing import Final

import httpx

from litellm.constants import (
    EVICTED_LLM_CLIENT_CLOSE_GRACE_SECONDS,
    EVICTED_LLM_CLIENT_CLOSE_MAX_PENDING,
)

_CLOSABLE_ANYWHERE: Final = "closable-anywhere"
_CLOSABLE_ON_ANY_LOOP: Final = "closable-on-any-loop"

_BucketKey = str | int
_LOOP_TOKENS: Final[weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, int]] = weakref.WeakKeyDictionary()
_LOOP_TOKEN_COUNTER: Final = itertools.count()
_LOOP_TOKEN_LOCK: Final = threading.Lock()


@dataclass(frozen=True, slots=True)
class _Kept:
    """A strong reference with the call shape of ``weakref.ref``."""

    client: object

    def __call__(self) -> object:
        return self.client


@dataclass(frozen=True, slots=True)
class _PendingClose:
    """A queued close.

    The client is held weakly unless its owner marked it ``keep_until_closed``.

    ``needs_loop`` is set for a client whose close is a coroutine; those can only
    be closed from the event loop they were evicted on, recorded in ``loop_token``.
    A client that closes synchronously carries neither constraint.
    """

    client_ref: "weakref.ref[object] | _Kept"
    loop_token: int | None
    needs_loop: bool
    close_after: float


def _bucket_key(pending: _PendingClose) -> _BucketKey:
    """Which reaps can close this entry: any at all, any running a loop, or one loop's."""
    if not pending.needs_loop:
        return _CLOSABLE_ANYWHERE
    if pending.loop_token is None:
        return _CLOSABLE_ON_ANY_LOOP
    return pending.loop_token


def running_loop_token() -> int | None:
    try:
        loop: Final = asyncio.get_running_loop()
    except RuntimeError:
        return None
    try:
        token: Final[int | None] = _LOOP_TOKENS.get(loop)
        if token is not None:
            return token
        with _LOOP_TOKEN_LOCK:
            return _LOOP_TOKENS.setdefault(loop, next(_LOOP_TOKEN_COUNTER))
    except TypeError:
        return id(loop)


def _loop_is_gone(loop: asyncio.AbstractEventLoop | None) -> bool:
    return loop is None or loop.is_closed()


def _loop_is_idle(loop: asyncio.AbstractEventLoop | None) -> bool:
    return loop is not None and not loop.is_closed() and not loop.is_running()


def _held_weakly(pending: _PendingClose) -> _PendingClose | None:
    client: Final = pending.client_ref()
    if client is None:
        return None
    if isinstance(pending.client_ref, _Kept):
        return replace(pending, client_ref=weakref.ref(client))
    return pending


def _close_function(client: object) -> Callable[[], object] | None:
    close_fn: Final[Callable[[], object] | None] = getattr(client, "aclose", None) or getattr(client, "close", None)
    return close_fn


def _mounted_transports(holder: object) -> tuple[object, ...]:
    mounts: Final[object] = getattr(holder, "_mounts", None)
    if not isinstance(mounts, dict):
        return ()
    return tuple(
        mounted
        for mounted in mounts.values()  # pyright: ignore[reportUnknownVariableType]  # untyped httpx mount map
        if isinstance(mounted, (httpx.AsyncBaseTransport, httpx.BaseTransport))
    )


def _transports_of(client: object) -> tuple[object, ...]:
    """The httpx transports behind an SDK wrapper, a litellm handler, or a bare client, proxy mounts included."""
    for holder in (getattr(client, "_client", None), getattr(client, "client", None), client):
        transport: object = getattr(holder, "_transport", None)
        if transport is not None:
            return (transport, *_mounted_transports(holder))
    return ()


def _connection_is_idle(connection: object) -> bool:
    """A pooled connection is idle unless it is servicing a request."""
    is_idle: Final[object] = getattr(connection, "is_idle", None)
    return bool(is_idle()) if callable(is_idle) else True


def _pool_has_busy_connection(transport: object) -> bool | None:
    """Whether the httpcore pool behind the transport is servicing a request.

    ``None`` when there is no such pool, so the caller can ask the other backend.
    """
    pooled: Final[object] = getattr(getattr(transport, "_pool", None), "connections", None)
    if not isinstance(pooled, (list, tuple)):
        return None
    return any(
        not _connection_is_idle(connection)  # pyright: ignore[reportUnknownArgumentType]  # untyped pool list
        for connection in pooled  # pyright: ignore[reportUnknownVariableType]  # untyped pool list
    )


def _transport_in_flight(transport: object) -> bool:
    spread_in_flight: Final[object] = getattr(transport, "has_request_in_flight", None)
    if callable(spread_in_flight):
        return bool(spread_in_flight())
    pooled_busy: Final = _pool_has_busy_connection(transport)
    if pooled_busy is not None:
        return pooled_busy
    session: Final[object] = getattr(transport, "client", None)
    return bool(getattr(getattr(session, "connector", None), "_acquired", None))


def _has_connection_in_flight(client: object) -> bool:
    """Whether the client is servicing a request right now.

    Both connection backends litellm uses already account for the connections
    they have handed out, so this reads the client's own lease accounting rather
    than inferring it from elapsed time: httpcore reports a non-idle connection
    for the whole of a response including a stream, and aiohttp holds the
    connection in ``_acquired`` over the same span.

    A client that cannot answer is reported as idle, which leaves the grace
    window as the only guard, exactly as it was before this check existed.
    """
    try:
        if getattr(getattr(client, "connection_pool", None), "_in_use_connections", None):
            return True
        return any(_transport_in_flight(transport) for transport in _transports_of(client))
    except Exception:  # noqa: BLE001 - a client that cannot report its state is treated as idle
        return False


async def _close_quietly(closing: Awaitable[object]) -> None:
    with contextlib.suppress(Exception):
        await closing


class EvictedClientCloser:
    """Closes evicted, litellm-owned clients once they are idle and out of grace."""

    def __init__(
        self,
        grace_seconds: float = EVICTED_LLM_CLIENT_CLOSE_GRACE_SECONDS,
        max_pending: int = EVICTED_LLM_CLIENT_CLOSE_MAX_PENDING,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._grace_seconds = grace_seconds
        self._max_pending = max_pending
        self._clock = clock
        self._owned: weakref.WeakKeyDictionary[object, bool] = weakref.WeakKeyDictionary()
        self._buckets: dict[_BucketKey, deque[_PendingClose]] = {}  # mutable-ok: deadline-ordered queues
        self._watched_loops: dict[int, weakref.ref[asyncio.AbstractEventLoop]] = {}  # mutable-ok: loops of buckets
        self._pending_count = 0
        self._queue_lock = threading.Lock()  # the cache is reachable from every worker thread's loop
        self._close_tasks: set[asyncio.Task[None]] = set()  # mutable-ok: strong refs to running closes

    def mark_owned(self, client: object, keep_until_closed: bool = False) -> None:
        """Record that litellm created this client, so it may be closed on eviction.

        ``keep_until_closed`` is for a client that is freed on its last reference
        without closing itself: the queue then holds it until it is closed.
        """
        try:
            self._owned[client] = keep_until_closed
        except TypeError:
            pass  # values that cannot be weak-referenced are never litellm clients

    def _is_owned(self, client: object) -> bool:
        try:
            return client in self._owned
        except TypeError:
            return False  # unhashable values are never litellm clients

    def schedule(self, client: object) -> None:
        """Queue an evicted client for closing once it is idle and out of grace.

        Past ``max_pending`` the client is left to the collector instead, so a
        workload that churns the cache cannot grow this queue without bound.
        Every queued entry comes due within one grace window, so the capacity it
        occupies is returned within that window rather than held.
        """
        if client is None or not self._is_owned(client):
            return
        close_fn: Final = _close_function(client)
        if close_fn is None:
            return
        loop_token: Final = running_loop_token()
        needs_loop: Final = inspect.iscoroutinefunction(close_fn)
        if self._pending_count >= self._max_pending:
            self._discard_dead_loops()
            if self._pending_count >= self._max_pending:
                return
        self._enqueue(
            _PendingClose(
                client_ref=_Kept(client) if self._owned.get(client) else weakref.ref(client),
                loop_token=loop_token,
                needs_loop=needs_loop,
                close_after=self._clock() + self._grace_seconds,
            )
        )

    def reap(self) -> None:
        """Close every queued client that is due, idle, and closable from here.

        Called from the cache's read path, so the empty-queue exit comes first and
        the work done past it is proportional to what is due, not to the queue.
        """
        if not self._pending_count:
            return
        now: Final = self._clock()
        for pending in self._take_due(running_loop_token(), now):
            client = pending.client_ref()
            if client is None:
                continue
            if _has_connection_in_flight(client):
                self._enqueue(replace(pending, close_after=now + self._grace_seconds))
                continue
            self._close(client)

    @property
    def pending_count(self) -> int:
        return self._pending_count

    def _watch_loop_locked(self, loop_token: int) -> None:
        if loop_token in self._watched_loops:
            return
        try:
            self._watched_loops[loop_token] = weakref.ref(asyncio.get_running_loop())
        except TypeError:
            return

    def _discard_dead_loops(self) -> None:
        with self._queue_lock:
            self._discard_dead_loops_locked()

    def _discard_dead_loops_locked(self) -> None:
        watched: Final = tuple((token, loop()) for token, loop in self._watched_loops.items())
        for loop_token in (token for token, loop in watched if _loop_is_gone(loop)):
            self._discard_dead_loop_token_locked(loop_token)
        now: Final = self._clock()
        for loop_token in (token for token, loop in watched if _loop_is_idle(loop)):
            self._release_overdue_holds_locked(loop_token, now)

    def _release_overdue_holds_locked(self, loop_token: int, now: float) -> None:
        bucket: Final = self._buckets.get(loop_token)
        if bucket is None:
            return
        overdue: Final = tuple(
            itertools.takewhile(lambda pending: pending.close_after + self._grace_seconds <= now, bucket)
        )
        if not overdue:
            return
        still_alive: Final = tuple(filter(None, map(_held_weakly, overdue)))
        for _ in overdue:
            bucket.popleft()
        bucket.extendleft(reversed(still_alive))
        self._pending_count -= len(overdue) - len(still_alive)

    def _discard_dead_loop_token_locked(self, loop_token: int) -> None:
        del self._watched_loops[loop_token]
        bucket: Final = self._buckets.pop(loop_token, None)
        if bucket is not None:
            self._pending_count -= len(bucket)

    def _enqueue(self, pending: _PendingClose) -> None:
        """Append to the entry's bucket, dropping any dead entries it queues behind.

        Deadlines only ever move forward, so appending keeps each bucket ordered
        by deadline, and entries whose client the collector already took sit at
        the front rather than having to be searched for.
        """
        with self._queue_lock:
            self._discard_dead_loops_locked()
            if pending.needs_loop and pending.loop_token is not None:
                self._watch_loop_locked(pending.loop_token)
            bucket: Final = self._buckets.setdefault(_bucket_key(pending), deque())
            while bucket and bucket[0].client_ref() is None:
                bucket.popleft()
                self._pending_count -= 1
            bucket.append(pending)
            self._pending_count += 1

    def _take_due(self, loop_token: int | None, now: float) -> tuple[_PendingClose, ...]:
        buckets = (
            (_CLOSABLE_ANYWHERE,) if loop_token is None else (_CLOSABLE_ANYWHERE, _CLOSABLE_ON_ANY_LOOP, loop_token)
        )
        with self._queue_lock:
            self._discard_dead_loops_locked()
            return tuple(pending for key in buckets for pending in self._drain_locked(key, now))

    def _drain_locked(self, key: _BucketKey, now: float) -> Iterator[_PendingClose]:
        bucket: Final = self._buckets.get(key)
        if bucket is None:
            return
        while bucket and bucket[0].close_after <= now:
            self._pending_count -= 1
            yield bucket.popleft()
        if not bucket:
            del self._buckets[key]

    def _close(self, client: object) -> None:
        close_fn: Final = _close_function(client)
        if close_fn is None:
            return
        try:
            closing: Final = close_fn()
        except Exception:  # noqa: BLE001 - a discarded client's close must never surface to callers
            return
        if not inspect.isawaitable(closing):
            return
        task: Final = asyncio.get_running_loop().create_task(_close_quietly(closing))
        self._close_tasks.add(task)
        task.add_done_callback(self._close_tasks.discard)


default_evicted_client_closer: Final = EvictedClientCloser()
