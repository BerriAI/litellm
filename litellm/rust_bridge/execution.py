from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Final, Protocol, TypeVar, cast  # noqa: TID251  # trusts the native stub at the binding boundary

_Call = TypeVar("_Call")


@dataclass(frozen=True, slots=True)
class Await:
    awaitable: Awaitable[object]


@dataclass(frozen=True, slots=True)
class Complete:
    value: object


@dataclass(frozen=True, slots=True)
class StreamOpen:
    head: object


@dataclass(frozen=True, slots=True)
class StreamChunk:
    chunk: object


@dataclass(frozen=True, slots=True)
class StreamPipe:
    socket: socket.socket


StreamStep = StreamOpen | StreamChunk | StreamPipe
Settled = Complete | StreamStep
Step = Await | Settled


class Execution(Protocol):
    def send(self, value: object) -> Step: ...

    def throw(self, error: BaseException) -> Step: ...

    def close(self) -> None: ...


_REOPENED: Final = "execution opened a stream twice"


def _headers(head: object) -> Mapping[str, object]:
    return cast("Mapping[str, object]", head)  # cast-ok: encode_stream_head always builds a str-keyed dict


_PIPE_READ_SIZE: Final = 1 << 18
_FRAME_ENDS: Final = (b"\n\n", b"\r\n\r\n")


def _whole_frames_end(buffered: bytes) -> int:
    return max((buffered.rfind(end) + len(end) for end in _FRAME_ENDS if end in buffered), default=0)


class _FramePipe:
    """The socket a native stream writes its remaining frames to, read as whole frames."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader: Final = reader
        self._writer: Final = writer
        self._held = b""

    @classmethod
    async def open(cls, pipe: socket.socket) -> _FramePipe:
        reader, writer = await asyncio.open_connection(sock=pipe)
        return cls(reader, writer)

    async def read(self) -> bytes | None:
        while True:
            data: bytes = await self._reader.read(_PIPE_READ_SIZE)
            if not data:
                held: Final = self._held
                self._held = b""
                return held or None
            buffered: Final = self._held + data
            end: Final = _whole_frames_end(buffered)
            self._held = buffered[end:]
            if end:
                return buffered[:end]

    def close(self) -> None:
        self._writer.close()


class StreamClosed(Exception):
    """Tells a streaming execution that its caller stopped reading."""


async def _settle(execution: Execution, step: Step) -> Settled:
    while isinstance(step, Await):
        try:
            value = await step.awaitable
        except GeneratorExit:
            raise
        except BaseException as error:
            step = execution.throw(error)  # rebind-ok: advance the execution protocol
        else:
            step = execution.send(value)  # rebind-ok: advance the execution protocol
    return step


def _settled(step: Step) -> Settled:
    if isinstance(step, Await):
        raise RuntimeError("sync call suspended")
    return step


def _hand_off(
    execution: Execution, step: Settled, open_stream: Callable[[Execution, object], object], cleanup: ExitStack
) -> object:
    match step:
        case Complete(value):
            return value
        case StreamOpen(head):
            stream: Final = open_stream(execution, head)
            cleanup.pop_all()
            return stream
        case StreamChunk():
            raise RuntimeError("execution yielded a chunk before opening a stream")


async def drive(execution: Execution, open_stream: Callable[[Execution, object], object]) -> object:
    with ExitStack() as cleanup:
        cleanup.callback(execution.close)
        return _hand_off(execution, await _settle(execution, execution.send(None)), open_stream, cleanup)


def run(execution: Execution, open_stream: Callable[[Execution, object], object]) -> object:
    with ExitStack() as cleanup:
        cleanup.callback(execution.close)
        return _hand_off(execution, _settled(execution.send(None)), open_stream, cleanup)


def synchronous(native: Callable[[_Call], object]) -> Callable[[_Call], object]:
    return lambda call: run(_execution(native(call)), SyncStream)


def asynchronous(
    native: Callable[[_Call], object], open_stream: Callable[[Execution, object], object] | None = None
) -> Callable[[_Call], Awaitable[object]]:
    return lambda call: drive(_execution(native(call)), open_stream or AsyncStream)


def _execution(value: object) -> Execution:
    return cast("Execution", value)  # cast-ok: native entrypoints return Execution per _rust.pyi


class AsyncStream(AsyncIterator[object]):
    """A streamed native call: each read resumes the execution until its next chunk."""

    def __init__(self, execution: Execution, head: object) -> None:
        self._execution: Final = execution
        self._done = False
        self._pipe: _FramePipe | None = None
        self._hidden_params: dict[str, object] = dict(_headers(head))  # mutable-ok: header writers mutate it

    def __aiter__(self) -> AsyncStream:
        return self

    async def __anext__(self) -> object:
        if self._done:
            raise StopAsyncIteration
        if self._pipe is not None:
            frames: Final = await self._read_pipe(self._pipe)
            if frames is not None:
                return frames
        try:
            step: Final = await _settle(self._execution, self._execution.send(None))
        except BaseException:
            self._finish()
            raise
        match step:
            case StreamChunk(chunk):
                return chunk
            case StreamPipe(pipe):
                self._pipe = await _FramePipe.open(pipe)
                return await self.__anext__()
            case Complete():
                self._finish()
                raise StopAsyncIteration
            case StreamOpen():
                self._finish()
                raise RuntimeError(_REOPENED)

    async def _read_pipe(self, pipe: _FramePipe) -> bytes | None:
        try:
            frames: Final = await pipe.read()
        except BaseException as error:
            self._close_pipe()
            try:
                await _settle(self._execution, self._execution.throw(error))
            finally:
                self._finish()
            raise
        if frames is None:
            self._close_pipe()
        return frames

    def _close_pipe(self) -> None:
        if self._pipe is not None:
            self._pipe.close()
            self._pipe = None

    async def aclose(self) -> None:
        if self._done:
            return
        self._done = True
        self._close_pipe()
        try:
            await _settle(self._execution, self._execution.throw(StreamClosed()))
        finally:
            self._execution.close()

    def _finish(self) -> None:
        self._done = True
        self._close_pipe()
        self._execution.close()


class SyncStream(Iterator[object]):
    """The sync form of `AsyncStream`; its execution never suspends on an awaitable."""

    def __init__(self, execution: Execution, head: object) -> None:
        self._execution: Final = execution
        self._done = False
        self._hidden_params: dict[str, object] = dict(_headers(head))  # mutable-ok: header writers mutate it

    def __iter__(self) -> SyncStream:
        return self

    def __next__(self) -> object:
        if self._done:
            raise StopIteration
        try:
            step: Final = _settled(self._execution.send(None))
        except BaseException:
            self._finish()
            raise
        match step:
            case StreamChunk(chunk):
                return chunk
            case StreamPipe():
                self._finish()
                raise RuntimeError("a sync stream cannot read a pipe")
            case Complete():
                self._finish()
                raise StopIteration
            case StreamOpen():
                self._finish()
                raise RuntimeError(_REOPENED)

    def close(self) -> None:
        if self._done:
            return
        try:
            _settled(self._execution.throw(StreamClosed()))
        finally:
            self._finish()

    def _finish(self) -> None:
        self._done = True
        self._execution.close()
