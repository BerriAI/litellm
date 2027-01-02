import os
import re
import secrets
import ssl
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socket import SHUT_RD, socket
from threading import BoundedSemaphore, Thread, Timer
from typing import Final

import click
import httpx2 as httpx

from litellm.proxy.antigravity import CODE_ASSIST_UPSTREAM_HEADER, CodeAssistHost

_MAX_BODY: Final = 16 * 1024 * 1024
_POST_PATH: Final = re.compile(r"/v1internal:[a-zA-Z]+(?:\?alt=sse)?")
_GET_PATH: Final = re.compile(r"/v1internal/operations/[a-zA-Z0-9_-]{1,256}")
_REQUEST_HEADERS: Final = ("accept", "authorization", "content-type", "user-agent", "x-goog-api-client")
_RESPONSE_HEADERS: Final = ("content-type", "retry-after")
_MAX_CONNECTIONS: Final = 8
_HEADER_DEADLINE_SECONDS: Final = 5


class _Forwarder(ThreadingHTTPServer):
    def __init__(
        self,
        address: tuple[str, int],
        endpoint: str,
        key: str,
        client: httpx.Client,
        upstream_host: CodeAssistHost,
        key_provider: Callable[[], str | None] | None,
    ) -> None:
        self.endpoint: Final = endpoint
        self.key: Final = key
        self.client: Final = client
        self.upstream_host: Final = upstream_host
        self.key_provider: Final = key_provider
        self.prefix: Final = "/" + secrets.token_urlsafe(24)
        self.slots: Final = BoundedSemaphore(_MAX_CONNECTIONS)
        super().__init__(address, _RelayHandler)

    def process_request(self, request: socket | tuple[bytes, socket], client_address: tuple[str, int]) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request: socket | tuple[bytes, socket], client_address: tuple[str, int]) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class _RelayHandler(BaseHTTPRequestHandler):
    server: _Forwarder  # pyright: ignore[reportIncompatibleVariableOverride]  # constructed only by _Forwarder
    request: socket
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        self.request.settimeout(15)
        super().setup()
        self.header_deadline: Timer = Timer(_HEADER_DEADLINE_SECONDS, self._stop_reading_headers)
        self.header_deadline.start()

    def finish(self) -> None:
        self.header_deadline.cancel()
        super().finish()

    def _stop_reading_headers(self) -> None:
        with suppress(OSError):
            self.request.shutdown(SHUT_RD)

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        self._forward(_POST_PATH)

    def do_GET(self) -> None:
        self._forward(_GET_PATH)

    def _forward(self, path_pattern: re.Pattern[str]) -> None:
        self.close_connection = True
        path: Final = self.path.removeprefix(self.server.prefix)
        if path == self.path or path_pattern.fullmatch(path) is None:
            self.send_error(404)
            return
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}" or self.headers.get("Origin"):
            self.send_error(403)
            return
        authorizations: Final = self.headers.get_all("Authorization") or ()
        if len(authorizations) != 1 or not authorizations[0].lower().startswith("bearer "):
            self.send_error(401)
            return
        self.header_deadline.cancel()
        sizes: Final = self.headers.get_all("Content-Length") or ()
        missing_post_length: Final = self.command == "POST" and not sizes
        if self.headers.get("Transfer-Encoding") or len(sizes) > 1 or missing_post_length:
            self.send_error(411)
            return
        size_text: Final = sizes[0] if sizes else "0"
        if not size_text.isascii() or not size_text.isdecimal() or len(size_text) > 8:
            self.send_error(400)
            return
        size: Final = int(size_text)
        if size > _MAX_BODY:
            self.send_error(413)
            return
        body: Final = self.rfile.read(size)
        if len(body) != size:
            self.send_error(400)
            return
        self._send(path, body)

    def _send(self, path: str, body: bytes) -> None:
        key: Final = self.server.key_provider() if self.server.key_provider is not None else self.server.key
        if key is None:
            self.send_error(401, "LiteLLM login expired. Sign in again and restart agy.")
            return
        headers: Final = {name: self.headers[name] for name in _REQUEST_HEADERS if self.headers.get(name) is not None}
        try:
            upstream: Final = self.server.client.send(
                self.server.client.build_request(
                    self.command,
                    self.server.endpoint + path,
                    headers={
                        **headers,
                        "x-litellm-api-key": key,
                        CODE_ASSIST_UPSTREAM_HEADER: self.server.upstream_host.value,
                    },
                    content=body,
                ),
                stream=True,
            )
        except httpx.HTTPError:
            self.send_error(502)
            return
        with closing(upstream):
            self.send_response(upstream.status_code)
            reply_headers: Final = dict(upstream.headers.items())
            for name in _RESPONSE_HEADERS:
                if (value := reply_headers.get(name)) is not None:
                    self.send_header(name, value)
            self.send_header("Connection", "close")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for chunk in upstream.iter_bytes():
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
            except (httpx.HTTPError, OSError):
                return


@contextmanager
def subscription_forwarder(
    endpoint: str,
    key: str,
    ca: str | None,
    *,
    upstream_host: CodeAssistHost,
    key_provider: Callable[[], str | None] | None = None,
    server_factory: type[_Forwarder] = _Forwarder,
) -> Generator[str, None, None]:
    os.environ.pop("SSLKEYLOGFILE", None)
    try:
        trust: Final = ssl.create_default_context(cafile=ca)
    except OSError:
        raise click.ClickException("Could not load the CA certificate for LiteLLM.") from None
    with (
        httpx.Client(
            verify=trust, trust_env=False, follow_redirects=False, timeout=httpx.Timeout(120, connect=5)
        ) as client,
        server_factory(("127.0.0.1", 0), endpoint, key, client, upstream_host, key_provider) as server,
    ):
        worker: Final = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}{server.prefix}"
        finally:
            server.shutdown()
            worker.join()
