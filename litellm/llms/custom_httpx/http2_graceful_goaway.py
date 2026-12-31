import asyncio
import contextlib
import functools
import threading
from collections.abc import Iterator, Mapping
from functools import cache
from typing import Final, cast  # noqa: TID251  # httpcore types Request.extensions as partly Unknown

import httpcore
import httpcore._async.http2
import httpcore._sync.http2
from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.errors import ErrorCodes
from h2.events import ConnectionTerminated, DataReceived, Event, ResponseReceived, StreamEnded, StreamReset
from h2.exceptions import NoAvailableStreamIDError, ProtocolError, StreamClosedError
from h2.stream import StreamClosedBy, StreamState
from hyperframe.frame import DataFrame, Frame, GoAwayFrame, RstStreamFrame
from typing_extensions import override

_AWAITING_AN_ANSWER: Final = frozenset({StreamState.OPEN, StreamState.HALF_CLOSED_LOCAL})
HTTP2_STREAM_OPENED: Final = "litellm_http2_stream_opened"
_WAKE_THE_READER: Final = b"litellm\0"


def _terminated_by(goaway: GoAwayFrame) -> ConnectionTerminated:
    event: Final = ConnectionTerminated()
    event.error_code = ErrorCodes.NO_ERROR
    event.last_stream_id = goaway.last_stream_id
    event.additional_data = goaway.additional_data or None
    return event


class _Refused(StreamReset):
    def __init__(self, stream_id: int) -> None:
        self.stream_id = stream_id
        self.error_code = ErrorCodes.REFUSED_STREAM
        self.remote_reset = True


class _Cancelled(StreamReset):
    def __init__(self, stream_id: int) -> None:
        self.stream_id = stream_id
        self.error_code = ErrorCodes.CANCEL
        self.remote_reset = False


class DrainingH2Connection(H2Connection):
    def __init__(self, config: H2Configuration) -> None:
        super().__init__(config=config)
        self._graceful_goaway: GoAwayFrame | None = None
        self._goaway_reported = False

    @property
    def draining(self) -> bool:
        return self._graceful_goaway is not None

    @property
    def has_data_to_send(self) -> bool:
        return bool(self._data_to_send)

    def report_goaway(self) -> ConnectionTerminated | None:
        goaway: Final = self._graceful_goaway
        if goaway is None or self._goaway_reported:
            return None
        self._goaway_reported = True
        return _terminated_by(goaway)

    def error_for_a_reset(
        self, stream_id: int, error: httpcore.RemoteProtocolError
    ) -> httpcore.RemoteProtocolError | httpcore.ConnectionNotAvailable:
        goaway: Final = self._graceful_goaway
        reasons: Final[tuple[object, ...]] = error.args
        if goaway is None or not any(isinstance(reason, StreamReset) for reason in reasons):
            return error
        if 0 < goaway.last_stream_id < stream_id:
            return httpcore.ConnectionNotAvailable()
        return httpcore.RemoteProtocolError(_terminated_by(goaway))

    def cancel_if_open(self, stream_id: int) -> None:
        stream: Final = self.streams.get(stream_id)
        if stream is None or stream.closed:
            return
        with contextlib.suppress(ProtocolError):
            self.reset_stream(stream_id, ErrorCodes.CANCEL)

    @override
    def get_next_available_stream_id(self) -> int:
        if self.draining:
            raise NoAvailableStreamIDError("The server is draining this connection with a GOAWAY")
        return super().get_next_available_stream_id()

    @override
    def _receive_goaway_frame(self, frame: GoAwayFrame) -> tuple[list[Frame], list[Event]]:  # mutable-ok: h2 API
        if frame.error_code != ErrorCodes.NO_ERROR:
            self._goaway_reported = True
            return super()._receive_goaway_frame(frame)
        self._graceful_goaway = frame
        return [], [_Refused(stream_id) for stream_id in self._awaiting_an_answer() if stream_id > frame.last_stream_id]

    @override
    def _receive_frame(self, frame: Frame) -> list[Event]:  # mutable-ok: h2 API
        events: Final = super()._receive_frame(frame)
        goaway: Final = self._graceful_goaway
        if goaway is None or self._awaits_an_answer_up_to(goaway.last_stream_id):
            return events
        report: Final = self.report_goaway()
        return events if report is None else [*events, report]

    @override
    def _handle_data_on_closed_stream(
        self,
        events: list[Event],  # mutable-ok: h2 API
        exc: StreamClosedError,
        frame: DataFrame,
    ) -> tuple[list[Frame], list[Event]]:  # mutable-ok: h2 API
        frames: Final = super()._handle_data_on_closed_stream(events, exc, frame)
        if self._stream_closed_by(frame.stream_id) is not StreamClosedBy.SEND_RST_STREAM:
            return frames
        replies, received = frames
        return [reply for reply in replies if not isinstance(reply, RstStreamFrame)], received

    def _awaiting_an_answer(self) -> Iterator[int]:
        return (
            stream_id for stream_id, stream in self.streams.items() if stream.state_machine.state in _AWAITING_AN_ANSWER
        )

    def _awaits_an_answer_up_to(self, last_stream_id: int) -> bool:
        return any(stream_id <= last_stream_id for stream_id in self._awaiting_an_answer())


class _ThreadSafeDrainingH2Connection(DrainingH2Connection):
    def __init__(self, config: H2Configuration) -> None:
        super().__init__(config=config)
        self._outgoing: Final = threading.Lock()
        self._opening_a_stream: Final = threading.Lock()
        self._stream_being_opened: int | None = None

    @override
    def _prepare_for_sending(self, frames: list[Frame]) -> None:  # mutable-ok: h2 API
        with self._outgoing:
            super()._prepare_for_sending(frames)

    @override
    def data_to_send(self, amount: int | None = None) -> bytes:
        with self._outgoing:
            return super().data_to_send(amount)

    @override
    def get_next_available_stream_id(self) -> int:
        _ = self._opening_a_stream.acquire()
        try:
            stream_id: Final = super().get_next_available_stream_id()
        except BaseException:
            self._opening_a_stream.release()
            raise
        self._stream_being_opened = stream_id
        return stream_id

    def done_opening(self, stream_id: int) -> None:
        if self._stream_being_opened != stream_id:
            return
        self._stream_being_opened = None
        self._opening_a_stream.release()


class _DrainingAsyncHTTP2Connection(httpcore.AsyncHTTP2Connection):
    def __init__(
        self, origin: httpcore.Origin, stream: httpcore.AsyncNetworkStream, keepalive_expiry: float | None = None
    ) -> None:
        super().__init__(origin=origin, stream=stream, keepalive_expiry=keepalive_expiry)
        self._draining_h2_state: Final = DrainingH2Connection(config=self.CONFIG)
        self._h2_state = self._draining_h2_state

    @override
    async def handle_async_request(self, request: httpcore.Request) -> httpcore.Response:
        try:
            return await super().handle_async_request(request)
        except httpcore.ConnectionNotAvailable as error:
            if isinstance(error.__context__, NoAvailableStreamIDError):
                await self._max_streams_semaphore.release()
            raise

    @override
    async def _receive_events(self, request: httpcore.Request, stream_id: int | None = None) -> None:
        try:
            await super()._receive_events(request, stream_id)
        except (httpcore.RemoteProtocolError, httpcore.NetworkError, httpcore.ReadTimeout):
            if stream_id is not None and self._events.get(stream_id):
                return
            goaway: Final = self._draining_h2_state.report_goaway()
            if goaway is None:
                raise
            self._connection_terminated = goaway
            await super()._receive_events(request, stream_id)

    @override
    async def _receive_stream_event(
        self, request: httpcore.Request, stream_id: int
    ) -> ResponseReceived | DataReceived | StreamEnded:
        try:
            return await super()._receive_stream_event(request, stream_id)
        except httpcore.RemoteProtocolError as error:
            replacement: Final = self._draining_h2_state.error_for_a_reset(stream_id, error)
            if replacement is error:
                raise
            raise replacement from error

    @override
    def is_available(self) -> bool:
        return super().is_available() and not self._draining_h2_state.draining

    @override
    async def _response_closed(self, stream_id: int) -> None:
        self._draining_h2_state.cancel_if_open(stream_id)
        await super()._response_closed(stream_id)

    @override
    async def _write_outgoing_data(self, request: httpcore.Request) -> None:
        if self._draining_h2_state.has_data_to_send:
            await asyncio.shield(super()._write_outgoing_data(request))
        elif self._write_exception is not None:
            raise self._write_exception


class _DrainingHTTP2Connection(httpcore.HTTP2Connection):
    def __init__(
        self, origin: httpcore.Origin, stream: httpcore.NetworkStream, keepalive_expiry: float | None = None
    ) -> None:
        super().__init__(origin=origin, stream=stream, keepalive_expiry=keepalive_expiry)
        self._draining_h2_state: Final = _ThreadSafeDrainingH2Connection(config=self.CONFIG)
        self._h2_state = self._draining_h2_state
        self._read_turn: Final = threading.Condition()
        self._reading = False

    @override
    def handle_request(self, request: httpcore.Request) -> httpcore.Response:
        try:
            return super().handle_request(request)
        except httpcore.ConnectionNotAvailable as error:
            if isinstance(error.__context__, NoAvailableStreamIDError):
                self._max_streams_semaphore.release()
            raise

    @override
    def _receive_events(self, request: httpcore.Request, stream_id: int | None = None) -> None:
        if not self._take_the_read_turn(stream_id):
            return
        try:
            self._receive_events_or_a_graceful_goaway(request, stream_id)
        finally:
            with self._read_turn:
                self._reading = False
                self._read_turn.notify_all()

    def _take_the_read_turn(self, stream_id: int | None) -> bool:
        with self._read_turn:
            _ = self._read_turn.wait_for(lambda: not self._reading or self._has_events(stream_id))
            if self._has_events(stream_id):
                return False
            self._reading = True
            return True

    def _has_events(self, stream_id: int | None) -> bool:
        return stream_id is not None and bool(self._events.get(stream_id))

    def _receive_events_or_a_graceful_goaway(self, request: httpcore.Request, stream_id: int | None) -> None:
        try:
            super()._receive_events(request, stream_id)
        except (httpcore.RemoteProtocolError, httpcore.NetworkError, httpcore.ReadTimeout):
            if self._has_events(stream_id):
                return
            goaway: Final = self._draining_h2_state.report_goaway()
            if goaway is None:
                raise
            self._connection_terminated = goaway
            super()._receive_events(request, stream_id)

    @override
    def _receive_stream_event(
        self, request: httpcore.Request, stream_id: int
    ) -> ResponseReceived | DataReceived | StreamEnded:
        try:
            return super()._receive_stream_event(request, stream_id)
        except httpcore.RemoteProtocolError as error:
            replacement: Final = self._draining_h2_state.error_for_a_reset(stream_id, error)
            if replacement is error:
                raise
            raise replacement from error

    @override
    def is_available(self) -> bool:
        return super().is_available() and not self._draining_h2_state.draining

    @override
    def _response_closed(self, stream_id: int) -> None:
        self._draining_h2_state.done_opening(stream_id)
        self._draining_h2_state.cancel_if_open(stream_id)
        super()._response_closed(stream_id)

    @override
    def _send_request_headers(self, request: httpcore.Request, stream_id: int) -> None:
        try:
            super()._send_request_headers(request=request, stream_id=stream_id)
        finally:
            self._draining_h2_state.done_opening(stream_id)
        extensions: Final = cast(Mapping[str, object], request.extensions)  # cast-ok: httpcore leaves it untyped
        opened: Final = extensions.get(HTTP2_STREAM_OPENED)
        if callable(opened):
            _ = opened(functools.partial(self._cancel, request, stream_id))

    def _cancel(self, request: httpcore.Request, stream_id: int) -> None:
        events: Final = self._events.get(stream_id)
        if events is None:
            return
        events.append(_Cancelled(stream_id))
        with contextlib.suppress(ProtocolError):
            self._h2_state.reset_stream(stream_id, ErrorCodes.CANCEL)
            self._h2_state.ping(_WAKE_THE_READER)
        threading.Thread(target=self._send_the_cancel, args=(request,), daemon=True).start()

    def _send_the_cancel(self, request: httpcore.Request) -> None:
        with contextlib.suppress(httpcore.NetworkError, httpcore.TimeoutException):
            self._write_outgoing_data(request)


@cache
def drain_http2_connections_on_graceful_goaway() -> None:
    httpcore._async.http2.AsyncHTTP2Connection = _DrainingAsyncHTTP2Connection
    httpcore._sync.http2.HTTP2Connection = _DrainingHTTP2Connection
