from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterator
from typing import Protocol, runtime_checkable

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


def _yield_then_close_sync(chunks: Iterator[bytes], response: httpx.Response) -> Generator[bytes, None, None]:
    try:
        yield from chunks
    finally:
        response.close()


def iter_bytes_then_close(response: httpx.Response, *, chunk_size: int | None = None) -> Generator[bytes, None, None]:
    return _yield_then_close_sync(response.iter_bytes(chunk_size=chunk_size), response)
