import asyncio
import socket
import struct
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast
from unittest import TestCase
from unittest.mock import Mock

import h11
import pytest
from uvicorn.config import Config
from uvicorn.server import ServerState

from litellm.proxy import pipelined_request_guard as guard

if TYPE_CHECKING:
    from uvicorn.protocols.http.h11_impl import H11Protocol


@pytest.mark.parametrize("parser", ("h11", "httptools"))
def test_parsed_overlap_aborts_transport_before_output(parser: str) -> None:
    transport: Final = Mock(spec=asyncio.Transport)
    cycle: Final = SimpleNamespace(
        more_body=False, response_complete=False, scope={"method": "GET", "path": "/", "headers": []}
    )
    conn: Final = Mock(spec=h11.Connection, their_state=h11.DONE, trailing_data=(b"incomplete", False))
    state: Final = SimpleNamespace(
        cycle=cycle,
        client=None,
        transport=transport,
        conn=conn if parser == "h11" else None,
        pipeline=() if parser == "h11" else (cycle,),
    )
    guard._receive(cast("H11Protocol", state), b"", lambda _: None, reset=True)
    transport.get_extra_info.return_value.setsockopt.assert_called_once_with(
        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
    )
    transport.abort.assert_called_once_with()
    transport.write.assert_not_called()


def test_known_pending_response_aborts_before_feeding_parser() -> None:
    cycle: Final = SimpleNamespace(
        more_body=False, response_complete=False, scope={"method": "GET", "path": "/", "headers": []}
    )
    transport: Final = Mock(spec=asyncio.Transport)
    protocol: Final = cast("H11Protocol", SimpleNamespace(cycle=cycle, client=None, transport=transport))
    feed: Final = Mock()
    guard._receive(protocol, b"partial", feed, reset=True)
    feed.assert_not_called()
    transport.abort.assert_called_once_with()
    transport.write.assert_not_called()


@pytest.mark.asyncio
async def test_selector_preserves_defaults_and_gives_reset_priority() -> None:
    assert guard.http_protocol(recycle_workers=False, reset_pipelined_requests=False) is None
    selected: Final = guard.http_protocol(
        recycle_workers=False, reset_pipelined_requests=True, log_pipelined_requests=True
    )
    assert selected is not None
    protocol: Final = selected(Config(Mock(), log_config=None), ServerState(), {})
    transport: Final = Mock(spec=asyncio.Transport)
    protocol.connection_made(transport)
    protocol.cycle = Mock(more_body=False, response_complete=False, scope={"method": "GET", "path": "/", "headers": []})
    protocol.data_received(b"fragment")
    transport.abort.assert_called_once_with()
    transport.write.assert_not_called()


@pytest.mark.parametrize(
    ("headers_and_body", "expected"),
    (
        (b"Host: test\r\nX-Amzn-Trace-Id: Root=id\r\n\r\n", "Root=id"),
        (b"Host: test\r\n\r\nX-Amzn-Trace-Id: body text\r\n", "-"),
        (b"X-Amzn-Trace-Id: partial", "-"),
        (b"X-Amzn-Trace-Id: control\x1b\r\n\r\n", "-"),
        (b"X-Amzn-Trace-Id: " + b"a" * 257 + b"\r\n\r\n", "-"),
    ),
)
def test_trace_logging_reads_only_complete_safe_headers(headers_and_body: bytes, expected: str) -> None:
    assert guard._trace_from_unread_headers(b"GET / HTTP/1.1\r\n" + headers_and_body) == expected


def test_httptools_logging_waits_for_parsed_headers_and_skips_repeat_notifications() -> None:
    pending: Final = SimpleNamespace(
        more_body=False,
        response_complete=False,
        scope={"method": "GET", "path": "/", "headers": [(b"x-amzn-trace-id", b"Root=pending")]},
    )
    parsed: Final = SimpleNamespace(more_body=True, scope={"headers": [(b"x-amzn-trace-id", b"Root=id")]})
    transport: Final = Mock(spec=asyncio.Transport)
    state: Final = SimpleNamespace(cycle=pending, pipeline=[], transport=transport, client=None)
    protocol: Final = cast("H11Protocol", state)

    def finish_headers(_: bytes) -> None:
        state.cycle = parsed
        state.pipeline.append(parsed)

    with TestCase().assertLogs(guard.verbose_proxy_logger, "WARNING") as captured:
        guard._receive(protocol, b"fragment", lambda _: None, reset=False)
        assert not captured.records
        guard._receive(protocol, b"headers", finish_headers, reset=False)
        guard._receive(protocol, b"body", lambda _: None, reset=False)
    assert len(captured.records) == 1
    assert captured.records[0].getMessage().endswith("pending=GET / pending_trace=Root=pending new_trace=Root=id")
    transport.abort.assert_not_called()


@pytest.mark.parametrize(
    ("servers", "warned_server"),
    (
        ({"run_hypercorn": True, "run_granian": False}, "--run_hypercorn"),
        ({"run_hypercorn": False, "run_granian": True}, "--run_granian"),
        ({"run_hypercorn": False, "run_granian": False}, None),
    ),
)
@pytest.mark.parametrize(
    ("flags", "warned_flag"),
    (
        ({"reset_pipelined_requests": False, "log_pipelined_requests": False}, None),
        ({"reset_pipelined_requests": True, "log_pipelined_requests": False}, "--reset_pipelined_requests"),
        ({"reset_pipelined_requests": False, "log_pipelined_requests": True}, "--log_pipelined_requests"),
        ({"reset_pipelined_requests": True, "log_pipelined_requests": True}, "--reset_pipelined_requests"),
    ),
)
def test_warns_only_when_the_guard_is_on_with_a_server_that_cannot_apply_it(
    servers: dict[str, bool], warned_server: str | None, flags: dict[str, bool], warned_flag: str | None
) -> None:
    warning: Final = guard.unsupported_server_warning(**flags, **servers)
    if warned_flag is not None and warned_server is not None:
        assert warning is not None
        assert warning.startswith(f"LiteLLM Proxy: {warned_flag} is not applied when using {warned_server},")
    else:
        assert warning is None


def test_connection_is_still_aborted_when_the_socket_refuses_the_linger_option() -> None:
    class Socket:
        def setsockopt(self, *_: object) -> None:
            raise OSError

    class Transport:
        aborted = False

        def get_extra_info(self, _: str) -> Socket:
            return Socket()

        def abort(self) -> None:
            self.aborted = True

    class Protocol:
        client = ("127.0.0.1", 1)
        transport = Transport()

    protocol: Final = Protocol()
    guard._reset(cast("H11Protocol", protocol))
    assert protocol.transport.aborted
