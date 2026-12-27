import asyncio
import contextlib
import dataclasses
import functools
import queue
import socket
import threading
from collections.abc import Callable, Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final

import h2.config
import h2.connection
import h2.events
import httpx2 as httpx
import pytest

import litellm
from litellm.llms.custom_httpx.aws_signature_rejection import (
    dropping_signature_rejected_connections,
    rejected_signature_sticks,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler, MaskedHTTPStatusError

_INVALID_SIGNATURE: Final = "InvalidSignatureException:http://internal.amazon.com/coral/com.amazon.coral.service/"
_ACCESS_DENIED: Final = "AccessDeniedException:http://internal.amazon.com/coral/com.amazon.coral.service/"
_SIGNATURE_MISMATCH: Final = "The request signature we calculated does not match the signature you provided."
_SIGNED_WITH: Final = "x-signed-with"
_RIGHT_SECRET: Final = "right-secret"
_WRONG_SECRET: Final = "wrong-secret"
_CLIENTS: Final = ("sync", "aiohttp", "httpx", "injected-httpx-transport")


def _signed_for(service: str) -> str:
    scope: Final = "/".join(("test-key-id", "20261224", "us-east-1", service, "aws4_request"))
    return f"AWS4-HMAC-SHA256 Credential={scope}, SignedHeaders=host;x-amz-date, Signature=test-signature"


_SAGEMAKER_SIGNED: Final = _signed_for("sagemaker")
_POLLY_SIGNED: Final = _signed_for("polly")
_BEDROCK_SIGNED: Final = _signed_for("bedrock")
_STICKY_SIGNATURES: Final = (_SAGEMAKER_SIGNED, _POLLY_SIGNED)


@dataclasses.dataclass(frozen=True, slots=True)
class _Endpoint:
    url: str
    connections: "queue.SimpleQueue[int]"


@dataclasses.dataclass(frozen=True, slots=True)
class _Answer:
    status: int
    text: str


def _refusal_body(rejection: str | None) -> bytes:
    message: Final = _SIGNATURE_MISMATCH if rejection == _INVALID_SIGNATURE else "User is not authorized"
    return f'{{"message":"{message}"}}'.encode()


def _head(status: str, rejection: str | None, length: int) -> bytes:
    error_type: Final = "" if rejection is None else f"x-amzn-ErrorType: {rejection}\r\n"
    return (
        f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n{error_type}Content-Length: {length}\r\n\r\n"
    ).encode()


def _sagemaker_like(
    rejection: str | None, connections: "queue.SimpleQueue[int]", body_released: threading.Event | None
) -> type[BaseHTTPRequestHandler]:
    class SageMakerLike(BaseHTTPRequestHandler):
        protocol_version: str = "HTTP/1.1"
        rejected_a_signature: bool = False

        def setup(self) -> None:
            super().setup()
            connections.put(self.client_address[1])

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.headers.get(_SIGNED_WITH) == _RIGHT_SECRET and not self.rejected_a_signature:
                answer: Final = b'{"Body":"answer"}'
                _ = self.wfile.write(_head("200 OK", None, len(answer)) + answer)
                return
            self.rejected_a_signature = (
                rejection == _INVALID_SIGNATURE and self.headers.get("Authorization") in _STICKY_SIGNATURES
            )
            body: Final = _refusal_body(rejection)
            if body_released is None:
                _ = self.wfile.write(_head("403 Forbidden", rejection, len(body)) + body)
                return
            _ = self.wfile.write(_head("403 Forbidden", rejection, len(body)))
            if not body_released.wait(5):
                self.close_connection = True
                return
            _ = self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    return SageMakerLike


@contextlib.contextmanager
def _sagemaker_like_endpoint(
    rejection: str | None, body_released: threading.Event | None = None
) -> Iterator[_Endpoint]:
    connections: Final = queue.SimpleQueue[int]()
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _sagemaker_like(rejection, connections, body_released))
    thread: Final = threading.Thread(target=functools.partial(server.serve_forever, poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield _Endpoint(f"http://127.0.0.1:{server.server_port}/endpoints/model/invocations", connections)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _handler(
    client: str,
    monkeypatch: pytest.MonkeyPatch,
    event_hooks: Mapping[str, list[Callable[..., object]]] | None = None,
) -> HTTPHandler | AsyncHTTPHandler:
    match client:
        case "sync":
            return HTTPHandler()
        case "injected-httpx-transport":
            return AsyncHTTPHandler(event_hooks=event_hooks, transport=httpx.AsyncHTTPTransport())
        case _:
            monkeypatch.setattr(litellm, "disable_aiohttp_transport", client == "httpx")
            return AsyncHTTPHandler(event_hooks=event_hooks)


async def _post(
    handler: HTTPHandler | AsyncHTTPHandler, url: str, secret: str, stream: bool, signed: str = _SAGEMAKER_SIGNED
) -> _Answer:
    headers: Final = {_SIGNED_WITH: secret, "Authorization": signed}
    try:
        response: Final = (
            handler.post(url, content=b"{}", headers=headers, stream=stream)
            if isinstance(handler, HTTPHandler)
            else await handler.post(url, content=b"{}", headers=headers, stream=stream)
        )
    except MaskedHTTPStatusError as error:
        return _Answer(error.status_code, error.text or "")
    body: Final = response.read() if isinstance(handler, HTTPHandler) else await response.aread()
    return _Answer(response.status_code, body.decode())


async def _close(handler: HTTPHandler | AsyncHTTPHandler) -> None:
    if isinstance(handler, HTTPHandler):
        handler.close()
        return
    await handler.close()


async def _rejected_then_retried(
    handler: HTTPHandler | AsyncHTTPHandler,
    endpoint: _Endpoint,
    first_secret: str,
    stream: bool,
    signed: str = _SAGEMAKER_SIGNED,
) -> tuple[_Answer, _Answer]:
    try:
        return (
            await _post(handler, endpoint.url, first_secret, stream, signed),
            await _post(handler, endpoint.url, _RIGHT_SECRET, stream, signed),
        )
    finally:
        await _close(handler)


@pytest.mark.parametrize("signed", _STICKY_SIGNATURES, ids=("sagemaker", "polly"))
@pytest.mark.parametrize("stream", (False, True), ids=("read-whole", "streamed"))
@pytest.mark.parametrize("client", _CLIENTS)
async def test_a_request_aws_rejects_for_its_signature_leaves_no_connection_for_a_correctly_signed_retry(
    client: str, stream: bool, signed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _sagemaker_like_endpoint(_INVALID_SIGNATURE) as endpoint:
        rejected, retried = await _rejected_then_retried(
            _handler(client, monkeypatch), endpoint, _WRONG_SECRET, stream, signed
        )

    assert (rejected.status, retried.status) == (403, 200)
    assert _SIGNATURE_MISMATCH in rejected.text
    assert endpoint.connections.qsize() == 2


@pytest.mark.parametrize("client", ("aiohttp", "httpx", "injected-httpx-transport"))
async def test_a_signature_rejection_whose_body_arrives_after_its_headers_leaves_no_connection_for_the_retry(
    client: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    body_released: Final = threading.Event()

    async def release_and_read_the_body(response: httpx.Response) -> None:
        body_released.set()
        _ = await response.aread()

    with _sagemaker_like_endpoint(_INVALID_SIGNATURE, body_released) as endpoint:
        rejected, retried = await _rejected_then_retried(
            _handler(client, monkeypatch, {"response": [release_and_read_the_body]}),
            endpoint,
            _WRONG_SECRET,
            stream=False,
        )

    assert (rejected.status, retried.status) == (403, 200)
    assert _SIGNATURE_MISMATCH in rejected.text
    assert endpoint.connections.qsize() == 2


async def test_a_request_queued_for_the_only_connection_aws_rejected_a_signature_on_gets_a_fresh_connection() -> None:
    body_released: Final = threading.Event()
    headers_arrived: Final = asyncio.Event()

    async def release_the_body_once_a_retry_queues(request: httpx.Request) -> None:
        if request.headers.get(_SIGNED_WITH) == _RIGHT_SECRET:
            body_released.set()

    async def note_the_headers(_: httpx.Response) -> None:
        headers_arrived.set()

    handler: Final = AsyncHTTPHandler(
        transport=httpx.AsyncHTTPTransport(limits=httpx.Limits(max_connections=1)),
        event_hooks={"request": [release_the_body_once_a_retry_queues], "response": [note_the_headers]},
    )
    with _sagemaker_like_endpoint(_INVALID_SIGNATURE, body_released) as endpoint:
        try:
            rejecting: Final = asyncio.create_task(_post(handler, endpoint.url, _WRONG_SECRET, stream=False))
            _ = await headers_arrived.wait()
            retried: Final = await _post(handler, endpoint.url, _RIGHT_SECRET, stream=False)
            rejected: Final = await rejecting
        finally:
            await handler.close()

    assert (rejected.status, retried.status) == (403, 200)
    assert endpoint.connections.qsize() == 2


@pytest.mark.parametrize(
    ("first_secret", "rejection", "first_status", "signed"),
    (
        (_RIGHT_SECRET, _INVALID_SIGNATURE, 200, _SAGEMAKER_SIGNED),
        (_WRONG_SECRET, _ACCESS_DENIED, 403, _SAGEMAKER_SIGNED),
        (_WRONG_SECRET, None, 403, _SAGEMAKER_SIGNED),
        (_WRONG_SECRET, _INVALID_SIGNATURE, 403, _BEDROCK_SIGNED),
    ),
    ids=("accepted", "refused-for-access", "refused-without-error-type", "rejected-signature-for-bedrock"),
)
@pytest.mark.parametrize("client", _CLIENTS)
async def test_a_connection_whose_request_aws_accepted_or_refused_for_another_reason_serves_the_next_request(
    client: str,
    first_secret: str,
    rejection: str | None,
    first_status: int,
    signed: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _sagemaker_like_endpoint(rejection) as endpoint:
        first, retried = await _rejected_then_retried(
            _handler(client, monkeypatch), endpoint, first_secret, stream=False, signed=signed
        )

    assert (first.status, retried.status) == (first_status, 200)
    assert endpoint.connections.qsize() == 1


@pytest.mark.parametrize(
    ("status_code", "headers", "request_headers", "rejected"),
    (
        (403, {"X-Amzn-ErrorType": _INVALID_SIGNATURE}, {"Authorization": _SAGEMAKER_SIGNED}, True),
        (403, {"x-amzn-errortype": "InvalidSignatureException"}, {"authorization": _SAGEMAKER_SIGNED}, True),
        (403, {"x-amzn-errortype": _ACCESS_DENIED}, {"Authorization": _SAGEMAKER_SIGNED}, False),
        (403, {"x-amzn-requestid": _INVALID_SIGNATURE}, {"Authorization": _SAGEMAKER_SIGNED}, False),
        (403, {}, {"Authorization": _SAGEMAKER_SIGNED}, False),
        (400, {"x-amzn-errortype": _INVALID_SIGNATURE}, {"Authorization": _SAGEMAKER_SIGNED}, False),
        (403, {"x-amzn-errortype": _INVALID_SIGNATURE}, {"Authorization": _POLLY_SIGNED}, True),
        (403, {"x-amzn-errortype": _INVALID_SIGNATURE}, {"Authorization": _BEDROCK_SIGNED}, False),
        (403, {"x-amzn-errortype": _INVALID_SIGNATURE}, {"Authorization": "Bearer test-token"}, False),
        (403, {"x-amzn-errortype": _INVALID_SIGNATURE}, {}, False),
    ),
)
def test_only_a_sagemaker_or_polly_request_that_aws_rejects_for_its_signature_counts_as_a_lasting_rejection(
    status_code: int, headers: Mapping[str, str], request_headers: Mapping[str, str], rejected: bool
) -> None:
    assert rejected_signature_sticks(status_code, headers, request_headers) is rejected


def _answer_http2_streams(listener: socket.socket, connections: "queue.SimpleQueue[int]") -> None:
    def converse(connection: socket.socket) -> None:
        peer: Final = h2.connection.H2Connection(h2.config.H2Configuration(client_side=False))
        peer.initiate_connection()
        connection.sendall(peer.data_to_send())
        with connection, contextlib.suppress(OSError):
            while data := connection.recv(65536):
                for event in peer.receive_data(data):
                    if isinstance(event, h2.events.RequestReceived) and event.stream_id is not None:
                        signed_right = (_SIGNED_WITH.encode(), _RIGHT_SECRET.encode()) in (event.headers or ())
                        status = b"200" if signed_right else b"403"
                        error_type = () if signed_right else ((b"x-amzn-errortype", _INVALID_SIGNATURE.encode()),)
                        peer.send_headers(event.stream_id, ((b":status", status), *error_type))
                        peer.send_data(event.stream_id, _refusal_body(_INVALID_SIGNATURE), end_stream=True)
                connection.sendall(peer.data_to_send())

    def accept() -> None:
        with contextlib.suppress(OSError):
            while True:
                connection = listener.accept()[0]
                connections.put(connection.fileno())
                threading.Thread(target=converse, args=(connection,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()


def test_a_signature_rejection_on_an_http2_connection_leaves_the_connection_to_its_other_streams(
    socket_dir: Path,
) -> None:
    path: Final = socket_dir / "provider.sock"
    connections: Final = queue.SimpleQueue[int]()
    with (
        socket.socket(socket.AF_UNIX) as listener,
        httpx.Client(
            transport=httpx.HTTPTransport(uds=str(path), http1=False, http2=True),
            timeout=5,
            event_hooks=dropping_signature_rejected_connections(None),
        ) as client,
    ):
        listener.bind(str(path))
        listener.listen()
        _answer_http2_streams(listener, connections)
        rejected: Final = client.get(
            "http://provider.test/invocations",
            headers={_SIGNED_WITH: _WRONG_SECRET, "Authorization": _SAGEMAKER_SIGNED},
        )
        retried: Final = client.get(
            "http://provider.test/invocations",
            headers={_SIGNED_WITH: _RIGHT_SECRET, "Authorization": _SAGEMAKER_SIGNED},
        )

    assert (rejected.http_version, rejected.status_code, retried.status_code) == ("HTTP/2", 403, 200)
    assert connections.qsize() == 1
