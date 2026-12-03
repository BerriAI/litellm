import math
from collections.abc import AsyncGenerator, AsyncIterator, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final, Protocol, runtime_checkable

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
