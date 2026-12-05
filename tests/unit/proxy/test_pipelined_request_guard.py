import asyncio
import importlib
import socket
import sys
from collections.abc import Iterator
from typing import Final

import pytest
import uvicorn
import uvicorn.protocols.http.auto
from uvicorn._types import ASGIReceiveCallable, ASGISendCallable, Scope

import litellm.proxy.pipelined_request_guard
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


def _request(path: str) -> bytes:
    return f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode()


async def _read_until_closed(reader: asyncio.StreamReader) -> bytes:
    try:
        return await asyncio.wait_for(reader.read(), timeout=5)
    except ConnectionResetError:
        return b""


async def _answers_on_one_connection(
    parser: str, *, recycle_workers: bool, reset_pipelined_requests: bool, sends: tuple[bytes, ...]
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
        recycle_workers=recycle_workers, reset_pipelined_requests=reset_pipelined_requests
    )
    config: Final = uvicorn.Config(
        app, log_config=None, ws="none", http=protocol if protocol is not None else parser, lifespan="off"
    )
    listener: Final = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server: Final = uvicorn.Server(config)
    serving: Final = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_connection("127.0.0.1", listener.getsockname()[1])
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
    parser: str, recycle_workers: bool, sends: tuple[bytes, ...]
) -> None:
    received: Final = await _answers_on_one_connection(
        parser, recycle_workers=recycle_workers, reset_pipelined_requests=True, sends=sends
    )
    assert received == b""


@pytest.mark.asyncio
async def test_without_the_guard_the_second_request_reads_the_first_response(parser: str) -> None:
    received: Final = await _answers_on_one_connection(
        parser,
        recycle_workers=False,
        reset_pipelined_requests=False,
        sends=(_request("/first"), _request("/last")),
    )
    assert received.index(b"answer to /first") < received.index(b"answer to /last")


@pytest.mark.asyncio
@pytest.mark.parametrize("recycle_workers", (False, True))
async def test_requests_sent_one_after_another_on_one_connection_are_all_answered(
    parser: str, recycle_workers: bool
) -> None:
    received: Final = await _answers_on_one_connection(
        parser,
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
@pytest.mark.parametrize("reset_pipelined_requests", (False, True))
def test_warns_only_when_the_guard_is_on_with_a_server_that_cannot_apply_it(
    servers: dict[str, bool], warned_server: str | None, reset_pipelined_requests: bool
) -> None:
    warning: Final = litellm.proxy.pipelined_request_guard.unsupported_server_warning(
        reset_pipelined_requests=reset_pipelined_requests, **servers
    )
    if reset_pipelined_requests and warned_server is not None:
        assert warning is not None
        assert warned_server in warning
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

    litellm.proxy.pipelined_request_guard._reset(Protocol())  # type: ignore[arg-type]
    assert Protocol.transport.aborted
