import contextlib
import socket
import struct
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

import h11

from litellm._logging import verbose_proxy_logger
from litellm.proxy.shutdown.recycling_http_protocol import RecyclingHTTPProtocol

if TYPE_CHECKING:
    from uvicorn.protocols.http.h11_impl import H11Protocol as AutoHTTPProtocol
    from uvicorn.protocols.http.h11_impl import RequestResponseCycle
else:
    from uvicorn.protocols.http.auto import AutoHTTPProtocol

_TRACE_HEADER: Final = b"x-amzn-trace-id"
_WARNING_EMITTED: Final = "_litellm_pipelined_warning_emitted"


def _response_is_unfinished_for_a_fully_read_request(protocol: AutoHTTPProtocol) -> bool:
    cycle: Final[object] = getattr(protocol, "cycle", None)
    return (
        cycle is not None
        and getattr(cycle, "more_body", True) is False
        and getattr(cycle, "response_complete", True) is False
    )


def _request_is_waiting_behind_response(protocol: AutoHTTPProtocol, *, received_behind_response: bool) -> bool:
    conn: Final[object] = getattr(protocol, "conn", None)
    if isinstance(conn, h11.Connection):
        return (
            conn.their_state is h11.DONE
            and _response_is_unfinished_for_a_fully_read_request(protocol)
            and bool(conn.trailing_data[0])
        )
    return received_behind_response or bool(getattr(protocol, "pipeline", None))


def _cycle(protocol: AutoHTTPProtocol) -> "RequestResponseCycle | None":
    # uvicorn declares cycle as always set, but it is None until the first request's headers are read
    cycle: Final[RequestResponseCycle | None] = protocol.cycle
    return cycle


def _pending_request(cycle: "RequestResponseCycle | None") -> tuple[str, str, str]:
    if cycle is None:
        return "-", "-", "-"
    path: Final = cycle.scope["path"][:256]
    return cycle.scope["method"], path if path.isprintable() else "-", _trace(cycle)


def _loggable_trace(value: bytes) -> str:
    if not value or len(value) > 256 or not all(32 <= byte < 127 for byte in value):
        return "-"
    return value.decode("ascii")


def _trace(cycle: "RequestResponseCycle | None") -> str:
    if cycle is None:
        return "-"
    return next(
        (_loggable_trace(value) for name, value in cycle.scope["headers"] if name.lower() == _TRACE_HEADER),
        "-",
    )


def _trace_from_unread_headers(unread: bytes) -> str:
    # Skip the request line and any partial last line. The first empty line ends the headers.
    for line in unread[:16384].split(b"\r\n")[1:-1]:
        if not line:
            break
        name, separator, value = line.partition(b":")
        if separator and name.lower() == _TRACE_HEADER:
            return _loggable_trace(value.strip(b" \t"))
    return "-"


def _warn(protocol: AutoHTTPProtocol, pending: "RequestResponseCycle | None", new_trace: str, *, reset: bool) -> None:
    method, path, trace = _pending_request(pending)
    verbose_proxy_logger.warning(
        "%s connection from %s because a new request arrived before the previous response finished. "
        "pending=%s %s pending_trace=%s new_trace=%s",
        "Resetting" if reset else "Not resetting (log only)",
        protocol.client,
        method,
        path,
        trace,
        new_trace,
    )


def _reset(protocol: AutoHTTPProtocol) -> None:
    try:
        sock: Final[object] = protocol.transport.get_extra_info("socket")
        set_socket_option: Final[object] = getattr(sock, "setsockopt", None)
        if callable(set_socket_option):
            with contextlib.suppress(OSError):
                set_socket_option(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    finally:
        protocol.transport.abort()


def _receive(protocol: AutoHTTPProtocol, data: bytes, feed: Callable[[bytes], None], *, reset: bool) -> None:
    received_behind_response: Final = bool(data) and _response_is_unfinished_for_a_fully_read_request(protocol)
    cycle_before: Final = _cycle(protocol)
    if reset and received_behind_response:
        try:
            _warn(protocol, cycle_before, _trace_from_unread_headers(data), reset=True)
        finally:
            _reset(protocol)
        return
    feed(data)
    if not _request_is_waiting_behind_response(protocol, received_behind_response=received_behind_response):
        return
    try:
        _warn_if_needed(protocol, cycle_before if received_behind_response else None, reset=reset)
    finally:
        if reset:
            _reset(protocol)


def _warn_if_needed(protocol: AutoHTTPProtocol, previous: "RequestResponseCycle | None", *, reset: bool) -> None:
    conn: Final[object] = getattr(protocol, "conn", None)
    queued: Final = bool(getattr(protocol, "pipeline", None))
    cycle: Final = _cycle(protocol)
    # h11 keeps the pending cycle. httptools installs the queued cycle when its headers are complete.
    pending: Final = cycle if isinstance(conn, h11.Connection) else previous
    if not reset:
        if not isinstance(conn, h11.Connection) and not queued:
            return
        if cycle is None or getattr(cycle, _WARNING_EMITTED, False):
            return
        setattr(cycle, _WARNING_EMITTED, True)
    trace: Final = (
        _trace_from_unread_headers(conn.trailing_data[0])
        if isinstance(conn, h11.Connection)
        else _trace(cycle)
        if queued
        else "-"
    )
    _warn(protocol, pending, trace, reset=reset)


class PipelinedRequestResetHTTPProtocol(AutoHTTPProtocol):
    def data_received(self, data: bytes) -> None:
        _receive(self, data, super().data_received, reset=True)


class RecyclingPipelinedRequestResetHTTPProtocol(RecyclingHTTPProtocol):
    def data_received(self, data: bytes) -> None:
        _receive(self, data, super().data_received, reset=True)


class PipelinedRequestLogHTTPProtocol(AutoHTTPProtocol):
    def data_received(self, data: bytes) -> None:
        _receive(self, data, super().data_received, reset=False)


class RecyclingPipelinedRequestLogHTTPProtocol(RecyclingHTTPProtocol):
    def data_received(self, data: bytes) -> None:
        _receive(self, data, super().data_received, reset=False)


def http_protocol(
    *, recycle_workers: bool, reset_pipelined_requests: bool, log_pipelined_requests: bool = False
) -> type[AutoHTTPProtocol] | None:
    if reset_pipelined_requests:
        return RecyclingPipelinedRequestResetHTTPProtocol if recycle_workers else PipelinedRequestResetHTTPProtocol
    if log_pipelined_requests:
        return RecyclingPipelinedRequestLogHTTPProtocol if recycle_workers else PipelinedRequestLogHTTPProtocol
    return RecyclingHTTPProtocol if recycle_workers else None


def unsupported_server_warning(
    *, reset_pipelined_requests: bool, run_hypercorn: bool, run_granian: bool, log_pipelined_requests: bool = False
) -> str | None:
    server: Final = "--run_hypercorn" if run_hypercorn else "--run_granian" if run_granian else None
    flag: Final = (
        "--reset_pipelined_requests"
        if reset_pipelined_requests
        else "--log_pipelined_requests"
        if log_pipelined_requests
        else None
    )
    if flag is None or server is None:
        return None
    return (
        f"LiteLLM Proxy: {flag} is not applied when using {server}, so a request that arrives "
        "before the previous response has finished is still answered in order. Use uvicorn or --run_gunicorn."
    )
