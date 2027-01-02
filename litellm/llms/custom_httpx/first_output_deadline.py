import contextlib
import dataclasses
import functools
import socket
import threading
import time
from collections.abc import Callable, Generator, Iterator, Mapping, MutableMapping
from contextvars import ContextVar
from types import MappingProxyType
from typing import Final, Protocol, TypeVar, cast, runtime_checkable  # noqa: TID251  # get_extra_info returns Any

import httpcore2 as httpcore
import httpx2 as httpx
from pydantic import TypeAdapter

from litellm.llms.custom_httpx.http2_graceful_goaway import HTTP2_STREAM_OPENED

_T = TypeVar("_T")
_UNCAPPED_TIMEOUT: Final = "litellm_timeout_before_first_output_cap"
_TIMEOUT_KINDS: Final = ("connect", "read", "write", "pool")
_TIMEOUTS: Final = TypeAdapter(dict[str, float | None])
_LATE_SENDS: Final = MappingProxyType(
    {
        "http11.send_request_headers.started": "The first output deadline passed while waiting for a connection",
        "http2.send_request_headers.started": "The first output deadline passed while waiting for an HTTP/2 stream",
    }
)


class FirstOutputDeadlinePassed(httpx.TimeoutException):
    pass


@runtime_checkable
class _TransportSocket(Protocol):
    def dup(self) -> socket.socket: ...


def _shut_down(connection: object) -> None:
    if isinstance(connection, socket.socket):
        with contextlib.suppress(OSError):
            socket.socket.shutdown(connection, socket.SHUT_RDWR)
        return
    if isinstance(connection, _TransportSocket):
        with contextlib.suppress(OSError), connection.dup() as duplicate:
            duplicate.shutdown(socket.SHUT_RDWR)


def shut_down_network_stream(network_stream: object) -> None:
    if isinstance(network_stream, httpcore.NetworkStream | httpcore.AsyncNetworkStream):
        _shut_down(cast("object", network_stream.get_extra_info("socket")))  # cast-ok: httpcore returns Any


def shut_down_connection(response: httpx.Response) -> None:
    network_stream: Final[object] = response.extensions.get("network_stream")
    shut_down_network_stream(network_stream)


class ReleasedAfter(httpx.SyncByteStream):
    __slots__ = ("_inner", "_release")

    def __init__(self, inner: httpx.SyncByteStream, release: Callable[[], None]) -> None:
        self._inner: Final = inner
        self._release: Final = release

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._inner)

    def close(self) -> None:
        self._release()
        self._inner.close()


class _OpenedResponses:
    __slots__ = ("_cancels", "_cut", "_guard", "_open", "_settled", "_started")

    def __init__(self) -> None:
        self._guard: Final = threading.Lock()
        self._started: float = time.monotonic()
        self._open: tuple[httpx.Response, ...] = ()
        self._cancels: tuple[Callable[[], None], ...] = ()
        self._settled: bool = False
        self._cut: bool = False

    @property
    def started(self) -> float:
        return self._started

    def restart(self) -> None:
        with self._guard:
            self._started = time.monotonic()

    def record(self, response: httpx.Response) -> None:
        stream: Final = response.stream
        if not response.http_version.startswith("HTTP/1.") or not isinstance(stream, httpx.SyncByteStream):
            return
        with self._guard:
            if self._settled or response.is_closed or any(opened is response for opened in self._open):
                return
            self._open = (*self._open, response)
        released: Final = ReleasedAfter(stream, functools.partial(self._forget, response))
        response.stream = released  # rebind-ok: a close must stop a cut from reaching its connection first

    def _forget(self, response: httpx.Response) -> None:
        with self._guard:
            self._open = tuple(opened for opened in self._open if opened is not response)

    def record_stream(self, cancel: Callable[[], None], seconds: float) -> bool:
        with self._guard:
            if self._settled:
                return self._cut
            if time.monotonic() >= self._started + seconds:
                return True
            self._cancels = (*self._cancels, cancel)
            return False

    def settle(self) -> None:
        with self._guard:
            self._open = ()
            self._cancels = ()
            self._settled = True

    def cut(self) -> tuple[Callable[[], None], ...]:
        with self._guard:
            for response in self._open:
                shut_down_connection(response)
            cancels: Final = self._cancels
            self._open = ()
            self._cancels = ()
            self._settled = True
            self._cut = True
            return cancels


@dataclasses.dataclass(frozen=True, slots=True)
class FirstOutputDue:
    seconds: float
    missed: Callable[[], Exception]
    _opened: _OpenedResponses = dataclasses.field(default_factory=_OpenedResponses, init=False, repr=False)

    @property
    def at(self) -> float:
        return self._opened.started + self.seconds

    def record(self, response: httpx.Response) -> None:
        self._opened.record(response)

    def record_stream(self, cancel: Callable[[], None]) -> None:
        if self._opened.record_stream(cancel, self.seconds):
            cancel()

    def settle(self) -> None:
        self._opened.settle()

    def restart(self) -> None:
        self._opened.restart()

    def cut(self) -> None:
        for cancel in self._opened.cut():
            cancel()


_DUE: Final[ContextVar[FirstOutputDue | None]] = ContextVar("litellm_first_output_due", default=None)


def call_due_by(due: FirstOutputDue, call: Callable[[], _T]) -> _T:
    token: Final = _DUE.set(due)
    try:
        return call()
    finally:
        _DUE.reset(token)


@contextlib.contextmanager
def outside_first_output_deadline() -> Generator[None]:
    token: Final = _DUE.set(None)
    try:
        yield
    finally:
        _DUE.reset(token)


def first_output_miss_or(error: Exception) -> Exception:
    due: Final = _DUE.get()
    return error if due is None or time.monotonic() < due.at else due.missed()


def _capped(timeout: float | None, remaining: float) -> float | None:
    if timeout is None:
        return remaining if remaining <= threading.TIMEOUT_MAX else None
    return min(timeout, remaining)


def _uncap(request: httpx.Request | httpcore.Request) -> None:
    extensions: Final = cast(MutableMapping[str, object], request.extensions)  # cast-ok: httpcore leaves it untyped
    if _UNCAPPED_TIMEOUT in extensions:
        extensions["timeout"] = extensions.pop(_UNCAPPED_TIMEOUT)


def _on_connection_event(due: FirstOutputDue, event: str, info: Mapping[str, object]) -> None:
    request: Final = info.get("request")
    if not isinstance(request, httpcore.Request):
        return
    if event.startswith("http2."):
        _uncap(request)
    late_send: Final = _LATE_SENDS.get(event)
    if late_send is not None and time.monotonic() >= due.at:
        raise FirstOutputDeadlinePassed(late_send)


def _cap_at_first_output_deadline(request: httpx.Request) -> None:
    due: Final = _DUE.get()
    if due is None:
        return
    remaining: Final = due.at - time.monotonic()
    if remaining <= 0:
        raise FirstOutputDeadlinePassed("The first output deadline passed before the request was sent", request=request)
    timeouts: Final = _TIMEOUTS.validate_python(request.extensions.get("timeout", {}))
    capped: Final = {kind: _capped(timeouts.get(kind), remaining) for kind in _TIMEOUT_KINDS}
    request.extensions[_UNCAPPED_TIMEOUT] = timeouts  # rebind-ok: an httpx request hook works by editing its request
    request.extensions["timeout"] = capped  # rebind-ok: an httpx request hook works by editing its request
    request.extensions["trace"] = functools.partial(_on_connection_event, due)  # rebind-ok: a request hook
    request.extensions[HTTP2_STREAM_OPENED] = due.record_stream  # rebind-ok: an httpx request hook edits its request


def _uncap_and_record_after_headers(response: httpx.Response) -> None:
    _uncap(response.request)
    due: Final = _DUE.get()
    if due is not None:
        due.record(response)


def first_output_deadline_hooks() -> Mapping[str, list[Callable[..., object]]]:  # mutable-ok: httpx takes hook lists
    return {"request": [_cap_at_first_output_deadline], "response": [_uncap_and_record_after_headers]}
