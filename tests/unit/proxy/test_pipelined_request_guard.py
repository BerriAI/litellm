import asyncio
import importlib
import logging
import socket
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Final, cast

import pytest
import uvicorn
import uvicorn.protocols.http.auto
from uvicorn._types import ASGIReceiveCallable, ASGISendCallable, Scope

import litellm.proxy.pipelined_request_guard
from litellm._logging import verbose_proxy_logger
import litellm.proxy.shutdown.recycling_http_protocol

_MODULES_BUILT_ON_UVICORNS_PARSER: Final = (
    uvicorn.protocols.http.auto,
    litellm.proxy.shutdown.recycling_http_protocol,
    litellm.proxy.pipelined_request_guard,
)


def _reload_protocols() -> None:
    for module in _MODULES_BUILT_ON_UVICORNS_PARSER:
        importlib.reload(module)


@pytest.fixture(params=("h11", "httptools"))
def parser(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    if request.param == "httptools":
        pytest.importorskip("httptools")
        yield "httptools"
        return
    with monkeypatch.context() as patched:
        patched.setitem(sys.modules, "httptools", None)
        _reload_protocols()
        yield "h11"
    _reload_protocols()


def _request(path: str, trace: str | None = None) -> bytes:
    trace_header: Final = "" if trace is None else f"X-Amzn-Trace-Id: {trace}\r\n"
    return f"GET {path} HTTP/1.1\r\nHost: localhost\r\n{trace_header}\r\n".encode()


@pytest.fixture
def warnings() -> Iterator[list[str]]:
    messages: Final[list[str]] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    handler: Final = Collect(level=logging.WARNING)
    verbose_proxy_logger.addHandler(handler)
    yield messages
    verbose_proxy_logger.removeHandler(handler)


async def _read_until_closed(reader: asyncio.StreamReader) -> bytes:
    try:
        return await asyncio.wait_for(reader.read(), timeout=5)
    except ConnectionResetError:
        return b""


async def _answers_on_one_connection(
    parser: str,
    socket_path: Path,
    *,
    recycle_workers: bool,
    reset_pipelined_requests: bool,
    sends: tuple[bytes, ...],
    log_pipelined_requests: bool = False,
) -> bytes:
    release_first: Final = asyncio.Event()

    async def app(scope: Scope, receive: ASGIReceiveCallable, send: ASGISendCallable) -> None:
        path: Final = str(scope["path"])
        if path == "/first":
            await release_first.wait()
        body: Final = f"answer to {path}".encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-length", str(len(body)).encode()), (b"connection", b"close")]
                if path == "/last"
                else [(b"content-length", str(len(body)).encode())],
            }
        )
        await send({"type": "http.response.body", "body": body})

    protocol: Final = litellm.proxy.pipelined_request_guard.http_protocol(
        recycle_workers=recycle_workers,
        reset_pipelined_requests=reset_pipelined_requests,
        log_pipelined_requests=log_pipelined_requests,
    )
    config: Final = uvicorn.Config(
        app, log_config=None, ws="none", http=protocol if protocol is not None else parser, lifespan="off"
    )
    listener: Final = socket.socket(socket.AF_UNIX)
    listener.bind(str(socket_path))
    server: Final = uvicorn.Server(config)
    serving: Final = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_unix_connection(str(socket_path))
        for chunk in sends:
            writer.write(chunk)
            await writer.drain()
            await asyncio.sleep(0.2)
        release_first.set()
        received: Final = await _read_until_closed(reader)
        writer.close()
        return received
    finally:
        server.should_exit = True
        await serving


@pytest.mark.asyncio
@pytest.mark.parametrize("recycle_workers", (False, True))
@pytest.mark.parametrize(
    "sends",
    (
        (_request("/first"), _request("/second")),
        (_request("/first") + _request("/second"),),
        (_request("/first"), _request("/second")[:20]),
    ),
    ids=(
        "second request arrives later",
        "both requests arrive together",
        "only part of the second request's headers arrived",
    ),
)
async def test_request_sent_before_previous_response_finished_gets_no_response(
    parser: str, socket_path: Path, recycle_workers: bool, sends: tuple[bytes, ...]
) -> None:
    received: Final = await _answers_on_one_connection(
        parser, socket_path, recycle_workers=recycle_workers, reset_pipelined_requests=True, sends=sends
    )
    assert received == b""


@pytest.mark.asyncio
async def test_without_the_guard_the_second_request_reads_the_first_response(parser: str, socket_path: Path) -> None:
    received: Final = await _answers_on_one_connection(
        parser,
        socket_path,
        recycle_workers=False,
        reset_pipelined_requests=False,
        sends=(_request("/first"), _request("/last")),
    )
    assert received.index(b"answer to /first") < received.index(b"answer to /last")


@pytest.mark.asyncio
@pytest.mark.parametrize("recycle_workers", (False, True))
async def test_log_only_warns_once_with_both_trace_ids_and_still_answers_in_order(
    parser: str, socket_path: Path, recycle_workers: bool, warnings: list[str]
) -> None:
    received: Final = await _answers_on_one_connection(
        parser,
        socket_path,
        recycle_workers=recycle_workers,
        reset_pipelined_requests=False,
        log_pipelined_requests=True,
        sends=(_request("/first", "Root=1-pending"), _request("/last", "Root=1-new")),
    )
    assert received.index(b"answer to /first") < received.index(b"answer to /last")
    assert [message.partition(" because ")[2] for message in warnings if "new request arrived" in message] == [
        "a new request arrived before the previous response finished. "
        "pending=GET /first pending_trace=Root=1-pending new_trace=Root=1-new"
    ]
    assert warnings[0].startswith("Not resetting (log only) connection from ")


@pytest.mark.asyncio
async def test_reset_warning_gives_the_pending_request_and_both_trace_ids(
    parser: str, socket_path: Path, warnings: list[str]
) -> None:
    received: Final = await _answers_on_one_connection(
        parser,
        socket_path,
        recycle_workers=False,
        reset_pipelined_requests=True,
        sends=(_request("/first", "Root=1-pending"), _request("/second", "Root=1-new")),
    )
    assert received == b""
    assert [message.partition(" because ")[2] for message in warnings if "new request arrived" in message] == [
        "a new request arrived before the previous response finished. "
        "pending=GET /first pending_trace=Root=1-pending new_trace=Root=1-new"
    ]
    assert warnings[0].startswith("Resetting connection from ")


@pytest.mark.asyncio
async def test_warning_gives_the_second_request_trace_when_both_requests_arrive_together(
    parser: str, socket_path: Path, warnings: list[str]
) -> None:
    await _answers_on_one_connection(
        parser,
        socket_path,
        recycle_workers=False,
        reset_pipelined_requests=True,
        sends=(_request("/first", "Root=1-pending") + _request("/second", "Root=1-new"),),
    )
    pending: Final = (
        "pending=GET /first pending_trace=Root=1-pending" if parser == "h11" else "pending=- - pending_trace=-"
    )
    assert [message.partition(" finished. ")[2] for message in warnings if "new request arrived" in message] == [
        f"{pending} new_trace=Root=1-new"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("recycle_workers", (False, True))
async def test_requests_sent_one_after_another_on_one_connection_are_all_answered(
    parser: str, socket_path: Path, recycle_workers: bool
) -> None:
    received: Final = await _answers_on_one_connection(
        parser,
        socket_path,
        recycle_workers=recycle_workers,
        reset_pipelined_requests=True,
        sends=(_request("/one"), _request("/two"), _request("/last")),
    )
    assert [received.count(f"answer to {path}".encode()) for path in ("/one", "/two", "/last")] == [1, 1, 1]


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
    warning: Final = litellm.proxy.pipelined_request_guard.unsupported_server_warning(**flags, **servers)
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
    litellm.proxy.pipelined_request_guard._reset(cast("uvicorn.protocols.http.auto.AutoHTTPProtocol", protocol))
    assert protocol.transport.aborted
