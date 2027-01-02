import asyncio
import contextvars
from types import TracebackType
from typing import Final

import anyio
from mcp.server.sse import SseServerTransport
from mcp.shared._stream_protocols import ReadStream, WriteStream
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCError, JSONRPCNotification, JSONRPCRequest, JSONRPCResponse, RequestId
from typing_extensions import Self

__all__ = ("SseServerTransport", "UnansweredRequests")

_CANCELLED_NOTIFICATION: Final = "notifications/cancelled"


class UnansweredRequests:
    """The client requests one legacy SSE connection has read and not yet answered on its stream."""

    def __init__(self) -> None:
        self._ids: frozenset[RequestId] = frozenset()
        self._all_answered: Final = asyncio.Event()
        self._all_answered.set()

    def note_read(self, item: SessionMessage | Exception) -> None:
        if isinstance(item, Exception):
            return
        message: Final = item.message
        if isinstance(message, JSONRPCRequest):
            self._ids = self._ids | {message.id}
            self._all_answered.clear()
        elif isinstance(message, JSONRPCNotification) and message.method == _CANCELLED_NOTIFICATION:
            self._settle((message.params or {}).get("requestId"))

    def note_written(self, item: SessionMessage) -> None:
        if isinstance(item.message, JSONRPCResponse | JSONRPCError):
            self._settle(item.message.id)

    def _settle(self, request_id: object) -> None:
        self._ids = frozenset(known for known in self._ids if known != request_id)
        if not self._ids:
            self._all_answered.set()

    async def wait_until_answered(self) -> None:
        await self._all_answered.wait()

    def track(
        self, read_stream: ReadStream[SessionMessage | Exception], write_stream: WriteStream[SessionMessage]
    ) -> tuple[ReadStream[SessionMessage | Exception], WriteStream[SessionMessage]]:
        return _TrackedReadStream(read_stream, self), _TrackedWriteStream(write_stream, self)


class _TrackedReadStream:
    def __init__(self, stream: ReadStream[SessionMessage | Exception], requests: UnansweredRequests) -> None:
        self._stream: Final = stream
        self._requests: Final = requests

    @property
    def last_context(self) -> contextvars.Context | None:
        return getattr(self._stream, "last_context", None)

    async def receive(self) -> SessionMessage | Exception:
        item: Final = await self._stream.receive()
        self._requests.note_read(item)
        return item

    async def aclose(self) -> None:
        await self._stream.aclose()

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> SessionMessage | Exception:
        try:
            return await self.receive()
        except anyio.EndOfStream:
            raise StopAsyncIteration from None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> bool | None:
        return await self._stream.__aexit__(exc_type, exc_val, exc_tb)


class _TrackedWriteStream:
    def __init__(self, stream: WriteStream[SessionMessage], requests: UnansweredRequests) -> None:
        self._stream: Final = stream
        self._requests: Final = requests

    async def send(self, item: SessionMessage, /) -> None:
        try:
            await self._stream.send(item)
        finally:
            self._requests.note_written(item)

    async def aclose(self) -> None:
        await self._stream.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> bool | None:
        return await self._stream.__aexit__(exc_type, exc_val, exc_tb)
