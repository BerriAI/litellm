import math
from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final, Generic, Protocol, TypeVar, runtime_checkable

import anyio
import httpx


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


async def _yield_then_close(chunks: AsyncIterator[bytes], response: httpx.Response) -> AsyncGenerator[bytes, None]:
    try:
        async for chunk in chunks:
            yield chunk
    finally:
        await response.aclose()


def aiter_bytes_then_close(response: httpx.Response, *, chunk_size: int | None = None) -> AsyncGenerator[bytes, None]:
    return _yield_then_close(response.aiter_bytes(chunk_size=chunk_size), response)


_FIRST_OUTPUT_READ: Final[ContextVar[anyio.CancelScope | None]] = ContextVar("first_output_read", default=None)


@contextmanager
def first_output_read(scope: anyio.CancelScope) -> Generator[None, None, None]:
    token: Final = _FIRST_OUTPUT_READ.set(scope)
    try:
        yield
    finally:
        _FIRST_OUTPUT_READ.reset(token)


def cut_at_first_output_deadline() -> bool:
    scope: Final = _FIRST_OUTPUT_READ.get()
    return scope is not None and scope.cancel_called


def first_output_arrived() -> None:
    scope: Final = _FIRST_OUTPUT_READ.get()
    if scope is not None and not scope.cancel_called:
        scope.deadline = math.inf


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
