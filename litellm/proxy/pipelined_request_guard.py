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


def _request_is_waiting_behind_response(protocol: AutoHTTPProtocol) -> bool:
    conn: Final[object] = getattr(protocol, "conn", None)
    if isinstance(conn, h11.Connection):
        return conn.their_state is h11.DONE and bool(conn.trailing_data[0])
    return bool(getattr(protocol, "pipeline", None))


def _reset(protocol: AutoHTTPProtocol) -> None:
    verbose_proxy_logger.warning(
        "Resetting connection from %s because a new request arrived before the previous response finished.",
        protocol.client,
    )
    set_socket_option: Final[object] = getattr(protocol.transport.get_extra_info("socket"), "setsockopt", None)
    if callable(set_socket_option):
        set_socket_option(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    protocol.transport.abort()


def _receive(protocol: AutoHTTPProtocol, data: bytes, feed: Callable[[bytes], None]) -> None:
    feed(data)
    if _request_is_waiting_behind_response(protocol):
        _reset(protocol)


class PipelinedRequestResetHTTPProtocol(AutoHTTPProtocol):
    def data_received(self, data: bytes) -> None:
        _receive(self, data, super().data_received)


class RecyclingPipelinedRequestResetHTTPProtocol(RecyclingHTTPProtocol):
    def data_received(self, data: bytes) -> None:
        _receive(self, data, super().data_received)


def http_protocol(*, recycle_workers: bool, reset_pipelined_requests: bool) -> type[AutoHTTPProtocol] | None:
    if reset_pipelined_requests:
        return RecyclingPipelinedRequestResetHTTPProtocol if recycle_workers else PipelinedRequestResetHTTPProtocol
    return RecyclingHTTPProtocol if recycle_workers else None


def unsupported_server_warning(*, reset_pipelined_requests: bool, run_hypercorn: bool, run_granian: bool) -> str | None:
    server: Final = "--run_hypercorn" if run_hypercorn else "--run_granian" if run_granian else None
    if not reset_pipelined_requests or server is None:
        return None
    return (
        f"LiteLLM Proxy: --reset_pipelined_requests is not applied when using {server}, so a request that arrives "
        "before the previous response has finished is still answered in order. Use uvicorn or --run_gunicorn."
    )
