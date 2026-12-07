"""Authenticated loopback inference for clients that store a static API key."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import socket
import ssl
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final
from urllib.parse import parse_qsl, urlsplit

import click
import httpx
import requests
from filelock import FileLock, Timeout
from pydantic import ValidationError
from typing_extensions import override

from litellm.constants import CLI_LOCAL_PROXY_RESOURCE_PATH, CLI_LOCAL_PROXY_ROUTES
from litellm.litellm_core_utils.cli_keyring import (
    KeyringVault,
    SecretErased,
    SecretFound,
    SecretMissing,
    SecretRead,
    SecretStored,
    SecretVault,
)
from litellm.litellm_core_utils.cli_token_utils import CliTokenRecord, get_cli_token_file_path
from litellm.litellm_core_utils.private_json import write_private_bytes

from .auth import CliTokenData, cli_context_obj, context_secret_vault, load_token
from .pkce_login import (
    PkceFailure,
    fresh_api_key,
    gateway_url_identity,
    gateway_urls_match,
    pkce_token_record,
    revoke_stored_credential,
    run_pkce_login,
)

_LOCAL_KEY: Final = KeyringVault(account="local-proxy-key")
_GATEWAY_LOGIN: Final = KeyringVault(account="local-proxy-login")
_RELOGIN: Final = "Run lite logout, then restart lite local-proxy to sign in again."
_RETRY_LOGIN: Final = "The local proxy login is temporarily unavailable. Retry the request."
_SIGNED_OUT: Final = "signed-out"
_MAX_BODY_BYTES: Final = 32 * 1024 * 1024
_REQUEST_HEADERS: Final = (
    "accept",
    "anthropic-beta",
    "anthropic-version",
    "content-type",
    "openai-beta",
    "user-agent",
    "x-litellm-session-id",
)
_RESPONSE_HEADERS: Final = (
    "content-encoding",
    "content-type",
    "retry-after",
    "x-litellm-response-cost",
    "x-request-id",
)
_MODEL_LIST_OPTIONS: Final = frozenset(
    ("client_version", "fallback_type", "healthy_only", "include_metadata", "return_wildcard_routes")
)


def _state_directory() -> Path:
    return Path(get_cli_token_file_path()).parent.with_name(".litellm-local-proxy")


def _lock(name: str, timeout: float) -> FileLock:
    directory: Final = _state_directory()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return FileLock(directory / f"{name}.lock", timeout=timeout, mode=0o600)


def _state_marker() -> Path:
    return _state_directory() / "local-proxy-initialized"


def _set_signed_out(marker: Path) -> None:
    # Missing and signed-out markers both block the relay. Never publish an empty marker here.
    try:
        marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_bytes(str(marker), _SIGNED_OUT.encode("ascii"))
    except OSError:
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            # A read-only directory can still contain a writable marker. Never truncate it.
            with marker.open("r+b") as existing:
                existing.write(_SIGNED_OUT.encode("ascii"))
                existing.flush()
                os.fsync(existing.fileno())
            return
        raise


def _parse_login(result: SecretRead) -> CliTokenRecord | None:
    if isinstance(result, SecretMissing):
        return None
    if isinstance(result, SecretFound):
        try:
            return CliTokenRecord.model_validate_json(result.blob)
        except ValidationError:
            raise click.ClickException(_RELOGIN) from None
    raise click.ClickException("Unlock your OS keychain to use the local proxy.")


def _write_login(vault: SecretVault, record: CliTokenData) -> None:
    if not isinstance(vault.write(json.dumps(record)), SecretStored):
        raise click.ClickException("Could not save the local proxy login to your OS keychain.")


def _key(vault: SecretVault) -> str:
    result: Final = vault.read()
    if isinstance(result, SecretFound):
        return result.blob
    if isinstance(result, SecretMissing):
        key: Final = secrets.token_urlsafe(32)
        if isinstance(vault.write(key), SecretStored):
            return key
    raise click.ClickException("Local proxy credentials require a working OS keychain.")


def _secure_url(url: str) -> bool:
    if gateway_url_identity(url) is None:
        return False
    parsed: Final = urlsplit(url)
    return parsed.scheme == "https" or (
        parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")
    )


def _oauth_session() -> requests.Session:
    session: Final = requests.Session()
    session.trust_env = False
    session.max_redirects = 0
    return session


def _route_allowed(method: str, target: str) -> bool:
    path, separator, query = target.partition("?")
    if path not in CLI_LOCAL_PROXY_ROUTES:
        return False
    if path != "/v1/models":
        # The Anthropic beta SDK appends this query to Messages requests.
        return method == "POST" and (not separator or (path == "/v1/messages" and query == "beta=true"))
    if method != "GET" or "#" in query:
        return False
    try:
        options: Final = parse_qsl(query, keep_blank_values=True, max_num_fields=len(_MODEL_LIST_OPTIONS))
    except ValueError:
        return False
    return all(name in _MODEL_LIST_OPTIONS for name, _ in options)


def clear_local_proxy_login() -> bool:
    """Sign out of the relay. Return false when an unmarked keychain could not be checked."""
    marker: Final = _state_marker()
    try:
        with _lock("state", 15):
            login: Final = _GATEWAY_LOGIN.read()
            if not marker.exists():
                saved: Final = (login, _LOCAL_KEY.read())
                if not any(isinstance(result, SecretFound) for result in saved):
                    if all(isinstance(result, SecretMissing) for result in saved):
                        return True
                    click.echo(
                        "Could not check for local proxy credentials in your OS keychain. "
                        "Restore access and run 'lite logout' again.",
                        err=True,
                    )
                    return False
            # Retain the latest refresh token until the gateway confirms revocation.
            _set_signed_out(marker)
            record: Final = _parse_login(login)
            if record is not None:
                if _login_client_id(record) is None:
                    raise click.ClickException("The local proxy is signed out, but its saved gateway login is invalid.")
                with _oauth_session() as http:
                    if revoke_stored_credential(record.model_dump(), http) is not None:
                        raise click.ClickException(
                            "The local proxy is signed out, but the gateway did not confirm revocation. Run lite logout again."
                        )
                if not isinstance(_GATEWAY_LOGIN.erase(), SecretErased):
                    raise click.ClickException("Could not remove the local proxy login from your OS keychain.")
            if not isinstance(_LOCAL_KEY.erase(), SecretErased):
                raise click.ClickException(
                    "Could not remove the local proxy key from your OS keychain. Run lite logout again."
                )
            marker.unlink(missing_ok=True)
            return True
    except (OSError, Timeout):
        raise click.ClickException("Could not clear the local proxy login. Run lite logout again.") from None


class _GatewayLoginUnavailable(Exception):
    pass


class LocalProxyServer(ThreadingHTTPServer):
    def __init__(
        self,
        port: int,
        base_url: str,
        local_key: str,
        client_id: str,
        vault: SecretVault,
        tls: ssl.SSLContext,
        *,
        now: Callable[[], float] = time.time,
        upstream_transport: httpx.BaseTransport | None = None,
        bind_and_activate: bool = True,
    ) -> None:
        super().__init__(("127.0.0.1", port), _LocalProxyHandler, bind_and_activate=bind_and_activate)
        self.base_url = base_url
        self.local_key = local_key.encode("ascii")
        self.client_id = client_id
        self.vault = vault
        self.tls = tls
        self.now = now
        self.upstream_transport = upstream_transport
        self._pending_login: CliTokenData | None = None

    @override
    def get_request(self) -> tuple[socket.socket, object]:
        accepted: Final[tuple[socket.socket, object]] = super().get_request()
        accepted[0].settimeout(15)
        return accepted

    @override
    def handle_error(self, request: object, client_address: object) -> None:
        click.echo("Local proxy request failed.", err=True)

    def _save_gateway_login(self, record: CliTokenData) -> None:
        # The old refresh token is already spent. Keep the new pair until it can be stored.
        self._pending_login = record
        _write_login(self.vault, record)
        self._pending_login = None

    def gateway_key(self) -> str | None:
        try:
            with _lock("state", 15), _oauth_session() as http:
                if not _login_active():
                    self._pending_login = None
                    return None
                record: Final = _parse_login(self.vault.read())
                if record is None or _login_client_id(record) != self.client_id:
                    return None
                if not gateway_urls_match(record.base_url, self.base_url):
                    return None
                pending: Final = self._pending_login
                if pending is not None:
                    self._save_gateway_login(pending)
                key: Final = fresh_api_key(
                    record.model_dump() if pending is None else pending,
                    self._save_gateway_login,
                    http,
                    reload=lambda: None,
                    now=self.now,
                )
        except click.ClickException as exc:
            raise _GatewayLoginUnavailable(exc.format_message()) from None
        except (OSError, Timeout):
            raise _GatewayLoginUnavailable(_RETRY_LOGIN) from None
        if key is None:
            raise _GatewayLoginUnavailable(
                "Could not renew the gateway credential. Retry the request. "
                "If the problem persists, run lite logout, then restart lite local-proxy to sign in again."
            )
        return key


class _LocalProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def relay(self) -> LocalProxyServer:
        server: Final = self.server
        assert isinstance(server, LocalProxyServer)
        return server

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass

    @override
    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        self._error(403 if code == 501 else code, "Request refused.")

    def _error(self, code: int, message: str) -> None:
        body: Final = json.dumps({"error": {"message": message}}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command != "HEAD":
            self.wfile.write(body)

    @override
    def handle_expect_100(self) -> bool:
        self._error(417, "Expect is unsupported.")
        return False

    def _authorized(self) -> bool:
        accounts: Final = self.headers.get_all("Authorization", []) + self.headers.get_all("x-api-key", [])
        if len(accounts) != 1:
            return False
        raw: Final = accounts[0]
        if "Authorization" in self.headers:
            scheme, _, value = raw.partition(" ")
            if scheme.lower() != "bearer":
                return False
            return hmac.compare_digest(self.relay.local_key, value.encode("latin-1"))
        return hmac.compare_digest(self.relay.local_key, raw.encode("latin-1"))

    def _forward(self) -> None:
        self.close_connection = True
        port: Final = self.relay.server_port
        hosts: Final = self.headers.get_all("Host", [])
        if hosts not in ([f"127.0.0.1:{port}"], [f"localhost:{port}"]) or "Origin" in self.headers:
            self._error(403, "Request refused.")
            return
        target: Final = self.requestline.split()[1]
        if not _route_allowed(self.command, target):
            self._error(403, "Route refused.")
            return
        if not self._authorized():
            self._error(401, "Use the local proxy key from lite local-proxy --show-key.")
            return
        lengths: Final = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers or len(lengths) > 1:
            self._error(400, "Unsupported request body.")
            return
        length: Final = lengths[0] if lengths else "0"
        if not length.isascii() or not length.isdecimal() or len(length) > 10:
            self._error(400, "Unsupported request body.")
            return
        if int(length) > _MAX_BODY_BYTES:
            self._error(413, "Request body too large.")
            return
        body: Final = self.rfile.read(int(length))
        if len(body) != int(length):
            return
        try:
            key: Final = self.relay.gateway_key()
        except _GatewayLoginUnavailable as exc:
            self._error(503, str(exc))
            return
        if key is None:
            self._error(401, _RELOGIN)
            return
        tags: Final = self.headers.get_all("x-litellm-tags", [])
        headers: Final = httpx.Headers(
            [
                *((name, self.headers[name]) for name in _REQUEST_HEADERS if name in self.headers),
                *(("baggage", value) for value in self.headers.get_all("baggage", [])),
                ("Authorization", f"Bearer {key}"),
                ("x-litellm-tags", ", ".join((*tags, "client=lite-local-proxy"))),
            ],
            encoding="latin-1",
        )
        with (
            httpx.Client(
                verify=self.relay.tls,
                trust_env=False,
                follow_redirects=False,
                timeout=httpx.Timeout(120, connect=10),
                transport=self.relay.upstream_transport,
            ) as http,
            suppress(OSError),
        ):
            self._stream(http, self.command, target, headers, body)

    def _stream(self, http: httpx.Client, method: str, target: str, headers: Mapping[str, str], body: bytes) -> None:
        started = False  # rebind-ok: once downstream headers are flushed only the stream can be closed
        try:
            with http.stream(method, self.relay.base_url + target, headers=headers, content=body) as response:
                if 300 <= response.status_code < 400:
                    self._error(502, "Gateway redirects are disabled.")
                    return
                self.send_response(response.status_code)
                for name in _RESPONSE_HEADERS:
                    if name in response.headers:
                        self.send_header(name, response.headers[name])
                self.send_header("Connection", "close")
                chunked: Final = response.status_code != 204 and self.request_version == "HTTP/1.1"
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                started = True  # rebind-ok: tracks the downstream response boundary
                if response.status_code == 204:
                    return
                for chunk in response.iter_raw():
                    if chunked:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    else:
                        self.wfile.write(chunk)
                if chunked:
                    self.wfile.write(b"0\r\n\r\n")
        except (httpx.RequestError, httpx.StreamError):
            if not started:
                self._error(502, "Could not reach the LiteLLM gateway.")

    do_GET = _forward
    do_POST = _forward


@click.command(name="local-proxy")
@click.option("--port", type=click.IntRange(1024, 65535), default=8766, show_default=True)
@click.option("--show-key", is_flag=True, help="Show the local API key to paste into your client.")
@click.pass_context
def local_proxy(ctx: click.Context, port: int, show_key: bool) -> None:
    """Serve a local endpoint for Copilot using a scoped gateway PKCE login.

    The gateway admin must set LITELLM_ENABLE_CLI_LOCAL_PROXY=true. Run with
    --show-key on first setup, then paste the printed URL and key into your
    client's provider settings. Add /chat/completions to the URL if the
    client asks for a full Chat Completions endpoint. Keep this command
    running while you use it.

    The gateway uses the account and team you approve in the browser.
    The local key stays the same through token renewal and relay restarts.
    If the gateway login expires after inactivity, run lite logout,
    then restart with --show-key to sign in and update the key in your client.
    """
    options: Final = cli_context_obj(ctx)
    try:
        with _lock("run", 0):
            with _lock("state", 15):
                saved: Final = _parse_login(_GATEWAY_LOGIN.read())
                if (saved is not None or _state_marker().exists()) and not _login_active():
                    raise click.ClickException(_RELOGIN)
                local_key: Final = _key(_LOCAL_KEY)
                if saved is None:
                    marker: Final = _state_marker()
                    marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    write_private_bytes(str(marker), b"")
            if (
                saved is not None
                and options.get("base_url_explicit")
                and not gateway_urls_match(options["base_url"], saved.base_url)
            ):
                raise click.ClickException("Run lite logout before switching the local proxy to another gateway.")
            login: Final = _login(ctx) if saved is None else saved
            client_id: Final = _login_client_id(login)
            if client_id is None:
                raise click.ClickException(_RELOGIN)
            with LocalProxyServer(
                port, login.base_url.rstrip("/"), local_key, client_id, _GATEWAY_LOGIN, ssl.create_default_context()
            ) as server:
                click.echo(f"Copilot base URL: http://127.0.0.1:{port}/v1")
                if show_key:
                    click.echo(f"Copilot API key: {local_key}")
                server.serve_forever()
    except Timeout:
        raise click.ClickException("A local proxy is already running or its login is busy.") from None
    except OSError:
        raise click.ClickException("Could not start the local proxy. Check the port and CLI directory.") from None
    except KeyboardInterrupt:
        pass


def _login_client_id(login: CliTokenRecord) -> str | None:
    if not _secure_url(login.base_url) or not login.refresh_token or login.expires_at is None:
        return None
    extra: Final = login.model_extra or {}
    client_id: Final = extra.get("client_id")
    endpoints: Final = (
        ("resource", CLI_LOCAL_PROXY_RESOURCE_PATH),
        ("token_endpoint", "/token"),
        ("revocation_endpoint", "/revoke"),
    )
    if not isinstance(client_id, str) or not client_id:
        return None
    if not all(gateway_urls_match(extra.get(name), login.base_url.rstrip("/") + path) for name, path in endpoints):
        return None
    return client_id


def _login(ctx: click.Context) -> CliTokenRecord:
    options: Final = cli_context_obj(ctx)
    previous: Final = load_token(vault=context_secret_vault(ctx)) or {}
    previous_url: Final = previous.get("base_url")
    base_url: Final = (
        options["base_url"] if options.get("base_url_explicit") or not isinstance(previous_url, str) else previous_url
    )
    if not _secure_url(base_url):
        raise click.ClickException("Use an HTTPS gateway URL.")
    with _oauth_session() as http:
        grant: Final = run_pkce_login(base_url, http, echo=click.echo, inference_only=True)
        if isinstance(grant, PkceFailure):
            raise click.ClickException("Gateway sign-in failed. Check the URL and local proxy setting.")
        token: Final = pkce_token_record(base_url, grant)
        with _lock("state", 15):
            if _login_active():
                _write_login(_GATEWAY_LOGIN, token)
                return CliTokenRecord.model_validate(token)
            if revoke_stored_credential(token, http) is not None:
                _write_login(_GATEWAY_LOGIN, token)
                _set_signed_out(_state_marker())
    raise click.ClickException("Local proxy sign-in was canceled by lite logout.")


def _login_active() -> bool:
    try:
        return _state_marker().read_text(encoding="ascii") == ""
    except FileNotFoundError:
        return False
