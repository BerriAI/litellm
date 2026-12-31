import asyncio
import gc
import math
import threading
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Iterator,
    Mapping,
)
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final, Generic, Protocol, TypeVar, runtime_checkable

import anyio
import httpx

from litellm.litellm_core_utils.attempt_settlement import release_in_background


@runtime_checkable
class SupportsAclose(Protocol):
    async def aclose(self) -> None: ...


async def aclose_if_supported(stream: object) -> None:
    if isinstance(stream, SupportsAclose):
        await stream.aclose()


@runtime_checkable
class SupportsClose(Protocol):
    def close(self) -> None: ...


def close_if_supported(stream: object) -> None:
    if isinstance(stream, SupportsClose):
        stream.close()


_CYCLIC_GC_RUNNING: Final = threading.Event()
_CLOSES_DEFERRED_FROM_GC: Final = ThreadPoolExecutor(max_workers=1, thread_name_prefix="litellm-gc-deferred-close")


def _track_cyclic_gc(phase: str, _info: Mapping[str, int]) -> None:
    if phase == "start":
        _CYCLIC_GC_RUNNING.set()
    else:
        _CYCLIC_GC_RUNNING.clear()


gc.callbacks.append(_track_cyclic_gc)


def close_outside_cyclic_gc(close: Callable[[], None]) -> None:
    """Runs a finalizer's close now, or on a worker thread when the cyclic collector is the one finalizing.

    The collector can run on a thread that holds httpcore's connection-pool lock, and closing a response takes that
    lock again, so closing inline there deadlocks the thread.
    """
    if _CYCLIC_GC_RUNNING.is_set():
        _ = _CLOSES_DEFERRED_FROM_GC.submit(close)
        return
    close()


def close_async_stream(close: Callable[[], Coroutine[object, object, None]]) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(close())
    else:
        _ = release_in_background(close())


def _completed_cleanly(task: asyncio.Task[None] | None) -> bool:
    if task is None or not task.done():
        return False
    return not task.cancelled() and task.exception() is None


class AsyncStreamCloser:
    def __init__(self) -> None:
        self._closing: asyncio.Task[None] | None = None
        self._closed = False

    async def aclose(self, close: Callable[[], Coroutine[object, object, None]]) -> None:
        if self._closed:
            return
        existing: Final = self._closing
        if _completed_cleanly(existing):
            self._closed = True
            self._closing = None
            return
        closing: Final = existing if existing is not None else release_in_background(close())
        self._closing = closing
        await asyncio.shield(closing)
        self._closed = True
        self._closing = None


class SyncStreamCleanup:
    _on_close: Callable[[], None] | None = None
    _on_aclose: Callable[[], Awaitable[None]] | None = None

    def set_sync_close_callback(
        self, callback: Callable[[], None], *, async_callback: Callable[[], Awaitable[None]] | None = None
    ) -> None:
        self._on_close = callback
        self._on_aclose = async_callback

    def close(self) -> None:
        callback: Final = self._on_close
        self._on_close = None
        if callback is not None:
            callback()

    async def aclose(self) -> None:
        if self._on_aclose is None:
            self.close()
        else:
            self._on_close = None
            await self._on_aclose()

    @contextmanager
    def close_on_iteration_end(self, close: Callable[[], None]) -> Generator[None, None, None]:
        try:
            yield
        except BaseException:
            if self._on_close is not None:
                with suppress(BaseException):
                    close()
            raise


class AsyncStreamCleanup:
    _on_aclose: Callable[[], Awaitable[None]] | None = None

    def set_async_stream_close_callback(self, callback: Callable[[], Awaitable[None]]) -> None:
        self._on_aclose = callback

    @property
    def has_callback(self) -> bool:
        return self._on_aclose is not None

    async def aclose(self) -> None:
        callback: Final = self._on_aclose
        self._on_aclose = None
        if callback is not None:
            await callback()

    @asynccontextmanager
    async def close_on_iteration_end(
        self, close: Callable[[], Awaitable[None]], *, on_cancel: Callable[[], None] | None = None
    ) -> AsyncGenerator[None, None]:
        try:
            yield
        except BaseException as error:
            if self._on_aclose is not None:
                with anyio.CancelScope(shield=True), suppress(BaseException):
                    if on_cancel is not None and isinstance(error, asyncio.CancelledError):
                        on_cancel()
                    else:
                        await close()
            raise


async def _yield_then_close(chunks: AsyncIterator[bytes], response: httpx.Response) -> AsyncGenerator[bytes, None]:
    try:
        async for chunk in chunks:
            yield chunk
    finally:
        await response.aclose()


def aiter_bytes_then_close(response: httpx.Response, *, chunk_size: int | None = None) -> AsyncGenerator[bytes, None]:
    return _yield_then_close(response.aiter_bytes(chunk_size=chunk_size), response)


class FirstOutputWatch:
    """
    A stream's first-output deadline, which the router arms with a fresh cancel scope for each read. A task started
    during an earlier read keeps that read's context, so it reports output through the watch to the read in progress.
    """

    def __init__(self) -> None:
        self._scope: anyio.CancelScope | None = None
        self.arrived = False

    @contextmanager
    def read(self, scope: anyio.CancelScope) -> Generator[None, None, None]:
        self._scope = scope
        token: Final = _FIRST_OUTPUT_READ.set(_FirstOutputRead(scope=scope, watch=self))
        try:
            yield
        finally:
            _FIRST_OUTPUT_READ.reset(token)

    def output_arrived(self) -> None:
        scope: Final = self._scope
        if scope is None or scope.cancel_called or anyio.current_time() >= scope.deadline:
            return
        self.arrived = True
        scope.deadline = math.inf


@dataclass(frozen=True, slots=True)
class _FirstOutputRead:
    scope: anyio.CancelScope
    watch: FirstOutputWatch


_FIRST_OUTPUT_READ: Final[ContextVar[_FirstOutputRead | None]] = ContextVar("first_output_read", default=None)


def cut_at_first_output_deadline() -> bool:
    read: Final = _FIRST_OUTPUT_READ.get()
    return read is not None and read.scope.cancel_called


def first_output_arrived() -> None:
    read: Final = _FIRST_OUTPUT_READ.get()
    if read is not None:
        read.watch.output_arrived()


def _yield_then_close_sync(chunks: Iterator[bytes], response: httpx.Response) -> Generator[bytes, None, None]:
    try:
        yield from chunks
    finally:
        response.close()


def iter_bytes_then_close(response: httpx.Response, *, chunk_size: int | None = None) -> Generator[bytes, None, None]:
    return _yield_then_close_sync(response.iter_bytes(chunk_size=chunk_size), response)


_ChunkT = TypeVar("_ChunkT")


class SyncStreamThatClosesItsResponse(Generic[_ChunkT]):
    def __init__(self, chunks: Iterator[_ChunkT], response: httpx.Response) -> None:
        self._chunks: Final = chunks
        self._response: Final = response

    @property
    def response(self) -> httpx.Response:
        return self._response

    def __iter__(self) -> Iterator[_ChunkT]:
        return self

    def __next__(self) -> _ChunkT:
        return next(self._chunks)

    def close(self) -> None:
        try:
            close_if_supported(self._chunks)
        finally:
            if not self._response.is_closed:
                self._response.close()


class AsyncStreamThatClosesItsResponse(Generic[_ChunkT]):
    def __init__(self, chunks: AsyncIterator[_ChunkT], response: httpx.Response) -> None:
        self._chunks: Final = chunks
        self._response: Final = response

    def __aiter__(self) -> AsyncIterator[_ChunkT]:
        return self

    async def __anext__(self) -> _ChunkT:
        return await anext(self._chunks)

    async def aclose(self) -> None:
        try:
            await aclose_if_supported(self._chunks)
        finally:
            if not self._response.is_closed:
                await self._response.aclose()
