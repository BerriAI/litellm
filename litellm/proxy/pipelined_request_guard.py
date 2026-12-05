import contextlib
import re
import socket
import struct
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

import h11

from litellm._logging import verbose_proxy_logger
from litellm.proxy.shutdown.recycling_http_protocol import RecyclingHTTPProtocol

if TYPE_CHECKING:
    from uvicorn.protocols.http.h11_impl import H11Protocol as AutoHTTPProtocol
else:
    from uvicorn.protocols.http.auto import AutoHTTPProtocol

_AMZN_TRACE_ID: Final = re.compile(rb"(?im)^x-amzn-trace-id:[ \t]*([^\r\n]{1,256})")
_FLAGGED_CYCLE: Final = "_litellm_pipelined_request_flagged_cycle"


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
        return conn.their_state is h11.DONE and bool(conn.trailing_data[0])
    return received_behind_response or bool(getattr(protocol, "pipeline", None))


def _pending_request(cycle: object) -> tuple[str, str, str]:
    scope: Final[object] = getattr(cycle, "scope", None)
    if not isinstance(scope, dict):
        return "-", "-", "-"
    trace: Final = next(
        (
            value.decode("latin-1")
            for name, value in scope.get("headers", ())
            if isinstance(name, bytes) and isinstance(value, bytes) and name.lower() == b"x-amzn-trace-id"
        ),
        "-",
    )
    return str(scope.get("method", "-")), str(scope.get("path", "-")), trace


def _warn(protocol: AutoHTTPProtocol, pending: object, data: bytes, *, reset: bool) -> None:
    method, path, trace = _pending_request(pending)
    stacked: Final = _AMZN_TRACE_ID.search(data[:16384])
    verbose_proxy_logger.warning(
        "%s connection from %s because a new request arrived before the previous response finished. "
        "pending=%s %s pending_trace=%s new_trace=%s",
        "Resetting" if reset else "Not resetting (log only)",
        protocol.client,
        method,
        path,
        trace,
        stacked.group(1).decode("latin-1") if stacked else "-",
    )


def _reset(protocol: AutoHTTPProtocol) -> None:
    set_socket_option: Final[object] = getattr(protocol.transport.get_extra_info("socket"), "setsockopt", None)
    try:
        if callable(set_socket_option):
            with contextlib.suppress(OSError):
                set_socket_option(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    finally:
        protocol.transport.abort()


def _receive(protocol: AutoHTTPProtocol, data: bytes, feed: Callable[[bytes], None], *, reset: bool) -> None:
    received_behind_response: Final = bool(data) and _response_is_unfinished_for_a_fully_read_request(protocol)
    cycle_before: Final[object] = getattr(protocol, "cycle", None)
    feed(data)
    if not _request_is_waiting_behind_response(protocol, received_behind_response=received_behind_response):
        return
    # httptools replaces protocol.cycle with the new request's once its headers are read, h11 keeps the pending one
    pending: Final[object] = (
        cycle_before
        if received_behind_response
        else getattr(protocol, "cycle", None)
        if isinstance(getattr(protocol, "conn", None), h11.Connection)
        else None
    )
    if reset or pending is None or getattr(protocol, _FLAGGED_CYCLE, None) is not pending:
        _warn(protocol, pending, data, reset=reset)
    setattr(protocol, _FLAGGED_CYCLE, pending)
    if reset:
        _reset(protocol)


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
