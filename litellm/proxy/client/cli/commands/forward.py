import json
import signal
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import FrameType
from typing import Final, Protocol

import click
import requests

from .agents import AgentRunError, resolve_api_key, verify_proxy_key
from .auth import cli_context_obj, context_secret_vault, get_stored_api_key
from .claude_settings import ClaudeSettingsError
from .up import ensure_fresh_login

DEFAULT_FORWARD_PORT: Final = 5484
KEY_RECHECK_SECONDS: Final = 30.0
_CONNECT_TIMEOUT_SECONDS: Final = 10.0
_READ_TIMEOUT_SECONDS: Final = 600.0
_CHUNK_BYTES: Final = 65536
_HOP_BY_HOP_HEADERS: Final = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
_CREDENTIAL_HEADERS: Final = frozenset(
    {"authorization", "x-api-key", "x-litellm-api-key", "api-key", "x-goog-api-key", "cookie"}
)
_REQUEST_HEADERS_NOT_FORWARDED: Final = _HOP_BY_HOP_HEADERS | _CREDENTIAL_HEADERS | {"host", "content-length"}
_RESPONSE_HEADERS_NOT_FORWARDED: Final = _HOP_BY_HOP_HEADERS | {"content-length", "set-cookie"}
_BODILESS_STATUSES: Final = frozenset({204, 304})


class _UpstreamBody(Protocol):
    def stream(self, amt: int, *, decode_content: bool) -> Iterable[bytes]: ...


class _UpstreamResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def headers(self) -> Mapping[str, str]: ...

    @property
    def raw(self) -> _UpstreamBody: ...

    def close(self) -> None: ...


class Upstream(Protocol):
    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        data: bytes | None,
        stream: bool,
        allow_redirects: bool,
        timeout: tuple[float, float],
    ) -> _UpstreamResponse: ...


def upstream_request_headers(headers: Iterable[tuple[str, str]], api_key: str) -> Mapping[str, str]:
    """What the caller sent, minus any credential of its own, plus the login's key"""
    kept: Final = {name: value for name, value in headers if name.lower() not in _REQUEST_HEADERS_NOT_FORWARDED}
    return {**kept, "Authorization": f"Bearer {api_key}"}


def is_local_caller(host: str | None, origin: str | None, port: int) -> bool:
    """A browser page reaching this port sends an Origin, and one that got here by DNS rebinding sends its own Host"""
    return origin is None and host in (f"127.0.0.1:{port}", f"localhost:{port}")


class RenewingKey:
    """The login's key, read from the store at most once per ``recheck_seconds``. One lock, so
    two requests arriving as the key nears expiry never both spend the single-use refresh token."""

    def __init__(
        self,
        load: Callable[[], str | None],
        clock: Callable[[], float] = time.monotonic,
        recheck_seconds: float = KEY_RECHECK_SECONDS,
    ) -> None:
        self._load: Final = load
        self._clock: Final = clock
        self._recheck_seconds: Final = recheck_seconds
        self._lock: Final = threading.Lock()
        self._key: str | None = None
        self._loaded_at: float | None = None

    def __call__(self) -> str | None:
        with self._lock:
            now: Final = self._clock()
            if self._key is None or self._loaded_at is None or now - self._loaded_at >= self._recheck_seconds:
                self._key = self._load()
                self._loaded_at = now
            return self._key


class ForwardServer(ThreadingHTTPServer):
    """A loopback-only listener that sends every request on to ``upstream_url`` as the signed-in user"""

    daemon_threads = True
    request_queue_size = 128

    def __init__(self, port: int, upstream_url: str, api_key: Callable[[], str | None], upstream: Upstream) -> None:
        super().__init__(("127.0.0.1", port), _ForwardHandler)
        self.upstream_url: Final = upstream_url.rstrip("/")
        self.api_key: Final = api_key
        self.upstream: Final = upstream

    @property
    def port(self) -> int:
        return self.server_address[1]

    @property
    def local_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class _ForwardHandler(BaseHTTPRequestHandler):
    server: ForwardServer  # pyright: ignore[reportIncompatibleVariableOverride]  # only ever constructed by ForwardServer
    protocol_version = "HTTP/1.1"

    def _forward(self) -> None:
        if not is_local_caller(self.headers.get("Host"), self.headers.get("Origin"), self.server.port):
            self._refuse(403, "lite forward only answers requests made to localhost by a program on this machine.")
            return
        if self.headers.get("Transfer-Encoding") is not None:
            self._refuse(411, "lite forward needs a Content-Length on requests with a body.")
            return
        api_key: Final = self.server.api_key()
        if api_key is None:
            self._refuse(401, "Your LiteLLM login has expired. Run `lite login --pkce` and retry.")
            return
        length: Final = int(self.headers.get("Content-Length") or 0)
        try:
            response: Final = self.server.upstream.request(
                self.command,
                self.server.upstream_url + self.path,
                headers=upstream_request_headers(self.headers.items(), api_key),
                data=self.rfile.read(length) if length else None,
                stream=True,
                allow_redirects=False,
                timeout=(_CONNECT_TIMEOUT_SECONDS, _READ_TIMEOUT_SECONDS),
            )
        except requests.RequestException as error:
            self._refuse(502, f"Could not reach the LiteLLM proxy at {self.server.upstream_url}: {error}")
            return
        try:
            self._relay(response)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        finally:
            response.close()

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _forward

    def _relay(self, response: _UpstreamResponse) -> None:
        self.send_response(response.status_code)
        for name, value in response.headers.items():
            if name.lower() not in _RESPONSE_HEADERS_NOT_FORWARDED:
                self.send_header(name, value)
        has_body: Final = self.command != "HEAD" and response.status_code not in _BODILESS_STATUSES
        length: Final = response.headers.get("Content-Length")
        chunked: Final = has_body and length is None and self.request_version != "HTTP/1.0"
        if length is not None:
            self.send_header("Content-Length", length)
        elif chunked:
            self.send_header("Transfer-Encoding", "chunked")
        elif has_body:
            self.close_connection = True
        else:
            self.send_header("Content-Length", "0")
        self.end_headers()
        if not has_body:
            return
        try:
            for piece in response.raw.stream(_CHUNK_BYTES, decode_content=False):
                if piece:
                    self.wfile.write(b"%x\r\n%b\r\n" % (len(piece), piece) if chunked else piece)
                    self.wfile.flush()
        except (requests.RequestException, OSError):
            self.close_connection = True
            return
        if chunked:
            self.wfile.write(b"0\r\n\r\n")

    def _refuse(self, status: int, message: str) -> None:
        body: Final = json.dumps({"error": {"message": message, "type": "lite_forward_error"}}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        self.close_connection = True

    def log_message(self, format: str, *args: object) -> None:
        return


def _key_source(ctx: click.Context, base_url: str) -> Callable[[], str | None]:
    if cli_context_obj(ctx).get("api_key_from_token_file"):
        ensure_fresh_login(ctx)
        return RenewingKey(lambda: get_stored_api_key(expected_base_url=base_url, vault=context_secret_vault(ctx)))
    static_key: Final = resolve_api_key(ctx)
    return lambda: static_key


@click.command(name="forward")
@click.option(
    "--port",
    type=click.IntRange(1, 65535),
    default=DEFAULT_FORWARD_PORT,
    show_default=True,
    help="Local port to listen on.",
)
@click.pass_context
def forward(ctx: click.Context, port: int) -> None:
    """Serve your LiteLLM proxy on localhost with your login attached, until stopped.

    Listens on 127.0.0.1 only and sends every request on to the proxy with the key
    from `lite login` (or an explicit --api-key), replacing any key the caller sent.
    A `lite login --pkce` key is renewed before it expires, so a tool that has
    nowhere to refresh a key (Codex, GitHub Copilot, an IDE) can point at this
    address with any placeholder key and keep working. Any program running on this
    machine as any user can make requests as you through this port while it is up.
    Press Ctrl-C to stop.
    """
    ctx_obj: Final = cli_context_obj(ctx)
    base_url: Final = ctx_obj["base_url"].rstrip("/")
    try:
        api_key: Final = _key_source(ctx, base_url)
        first_key: Final = api_key()
        if first_key is None:
            raise click.ClickException("No usable LiteLLM key found. Run `lite login --pkce` first.")
        verify_proxy_key(base_url, first_key)
        server: Final = ForwardServer(port, base_url, api_key, requests.Session())
    except (AgentRunError, ClaudeSettingsError) as error:
        raise click.ClickException(str(error))
    except OSError as error:
        raise click.ClickException(f"Could not listen on 127.0.0.1:{port}: {error}")

    click.echo(f"litellm: forwarding {server.local_url} to {base_url} with your login attached")
    click.echo(f"  Claude Code:        ANTHROPIC_BASE_URL={server.local_url}")
    click.echo(f"  OpenAI-compatible:  base URL {server.local_url}/v1")
    click.echo("Use any placeholder key in the tool. Any program on this machine can use this port as you.")
    click.echo("Press Ctrl-C to stop.")

    def _stop(_signum: int, _frame: FrameType | None) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    with server:
        server.serve_forever()
    click.echo("litellm: stopped forwarding.")


__all__ = [
    "DEFAULT_FORWARD_PORT",
    "ForwardServer",
    "RenewingKey",
    "forward",
    "is_local_caller",
    "upstream_request_headers",
]
