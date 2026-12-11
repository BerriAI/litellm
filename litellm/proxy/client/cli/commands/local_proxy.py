"""Authenticated loopback inference for clients that store a static API key."""

from __future__ import annotations

import errno
import hmac
import json
import os
import secrets
import socket
import ssl
import stat
import sys
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final, TypeAlias
from urllib.parse import parse_qsl, urlsplit

import click
import httpx
import requests
from click.core import ParameterSource
from filelock import FileLock, Timeout
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from typing_extensions import override

from litellm.constants import (
    CLI_LOCAL_PROXY_MODEL_LIST_OPTIONS,
    CLI_LOCAL_PROXY_RESOURCE_PATH,
    CLI_LOCAL_PROXY_ROUTE_METHODS,
)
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
    RefreshGrantRejected,
    fresh_api_key_with_lock_held,
    gateway_url_identity,
    gateway_urls_match,
    pkce_token_record,
    revoke_credential,
    revoke_stored_credential,
    run_pkce_login,
)

_RELOGIN: Final = "Run lite logout, then restart lite local-proxy to sign in again."
_RECOVER: Final = "To recover sign-in, run lite --base-url URL local-proxy --recover-login --show-key."
_RETRY_LOGIN: Final = "The local proxy login is temporarily unavailable. Retry the request."
_SIGNED_OUT: Final = "signed-out"
_TEMPORARY_NOTICE: Final = (
    "lite local-proxy is temporary. It will be deprecated and then unsupported once "
    "your client can refresh gateway credentials on its own."
)
_RESTORE_KEYCHAIN: Final = "Unlock or restore the OS keychain used to sign in."
_PRIVATE_STATE: Final = "The local proxy state must be a private directory owned by the current user, without symlinks."
_MAX_BODY_BYTES: Final = 32 * 1024 * 1024
_MAX_BUFFERED_BODY_BYTES: Final = 64 * 1024 * 1024
_MAX_CONNECTIONS: Final = 32
_ServerRequest: TypeAlias = socket.socket | tuple[bytes, socket.socket]
_REQUEST_HEADER_TIMEOUT: Final = 15
_REQUEST_BODY_TIMEOUT: Final = 30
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
_ALLOW_HTTP_GATEWAY: Final = "LITELLM_CLI_LOCAL_PROXY_ALLOW_HTTP_GATEWAY"


class _PendingRevocation(BaseModel, frozen=True):
    base_url: str | None
    client_id: str
    refresh_token: str = Field(repr=False)

    @property
    def endpoint(self) -> str | None:
        if self.base_url is None or not self.client_id or not _valid_gateway_url(self.base_url):
            return None
        return f"{self.base_url.rstrip('/')}/revoke"


_SAVED_LOGIN: Final = TypeAdapter(Mapping[str, object])
_REVOCATIONS: Final = TypeAdapter(tuple[_PendingRevocation, ...])


def _state_directory() -> Path:
    return Path(get_cli_token_file_path()).parent.with_name(".litellm-local-proxy")


def _has_private_state_directory(directory: Path) -> bool:
    try:
        info: Final = directory.lstat()
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode):
        raise click.ClickException(_PRIVATE_STATE)
    if not stat.S_ISDIR(info.st_mode):
        return False
    if hasattr(os, "geteuid") and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise click.ClickException(_PRIVATE_STATE)
    return True


def _state_keychain_id() -> Path:
    return _state_directory() / "keychain-id"


def _system_vault(account: str) -> KeyringVault:
    return KeyringVault(account=account, keychain_id_path=_state_keychain_id)


_LOCAL_KEY: Final[SecretVault] = _system_vault("local-proxy-key")
_GATEWAY_LOGIN: Final[SecretVault] = _system_vault("local-proxy-login")
_PENDING_REVOCATIONS: Final[SecretVault] = _system_vault("local-proxy-pending-revocations")


def _lock(name: str, timeout: float) -> FileLock:
    directory: Final = _state_directory()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not _has_private_state_directory(directory):
        raise click.ClickException(_PRIVATE_STATE)
    return FileLock(directory / f"{name}.lock", timeout=timeout, mode=0o600)


def _state_marker() -> Path:
    return _state_directory() / "local-proxy-initialized"


def _logout_complete_marker() -> Path:
    return _state_directory() / "logout-complete"


def _has_legacy_state(directory: Path) -> bool:
    # Earlier relay versions may leave only a pending revocation in the OS keychain.
    return (directory / "run.lock").exists() or (directory / "keychain-backend").exists()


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
            raise click.ClickException(f"{_RELOGIN} {_RECOVER}") from None
    raise click.ClickException(_RESTORE_KEYCHAIN)


def _write_login(vault: SecretVault, record: CliTokenData) -> None:
    if not isinstance(vault.write(json.dumps(record)), SecretStored):
        raise click.ClickException("Could not save the local proxy login to your OS keychain.")


def _key(vault: SecretVault, *, reuse: bool) -> str:
    result: Final = vault.read()
    if isinstance(result, SecretFound) and reuse:
        return result.blob
    if isinstance(result, (SecretFound, SecretMissing)):
        key: Final = secrets.token_urlsafe(32)
        if isinstance(vault.write(key), SecretStored):
            return key
    raise click.ClickException("Local proxy credentials require a working OS keychain.")


def _valid_gateway_url(url: str) -> bool:
    if gateway_url_identity(url) is None:
        return False
    parsed: Final = urlsplit(url)
    return parsed.scheme == "https" or (
        parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")
    )


def _gateway_url_allowed(url: str) -> bool:
    return _valid_gateway_url(url) and (urlsplit(url).scheme == "https" or os.getenv(_ALLOW_HTTP_GATEWAY) == "1")


def _oauth_session() -> requests.Session:
    session: Final = requests.Session()
    session.trust_env = False
    session.max_redirects = 0
    return session


def _pending_revocations() -> tuple[_PendingRevocation, ...]:
    pending: Final = _PENDING_REVOCATIONS.read()
    if isinstance(pending, SecretMissing):
        return ()
    if isinstance(pending, SecretFound):
        try:
            return _REVOCATIONS.validate_json(pending.blob)
        except ValidationError:
            raise click.ClickException("Could not read pending local proxy revocations from the OS keychain.") from None
    raise click.ClickException(f"Could not check pending local proxy revocations. {_RESTORE_KEYCHAIN}")


def _save_pending_revocations(pending: tuple[_PendingRevocation, ...]) -> None:
    if pending:
        stored: Final = _PENDING_REVOCATIONS.write(_REVOCATIONS.dump_json(pending).decode("utf-8"))
        if isinstance(stored, SecretStored):
            return
    elif isinstance(_PENDING_REVOCATIONS.erase(), SecretErased):
        return
    raise click.ClickException("Could not update pending local proxy revocations in the OS keychain.")


def _retry_pending_revocations() -> None:
    pending: Final = _pending_revocations()
    if not pending:
        return
    with _oauth_session() as http:
        remaining: Final = tuple(
            record
            for record in pending
            if (endpoint := record.endpoint) is None
            or not _gateway_url_allowed(endpoint)
            or revoke_credential(endpoint, record.client_id, record.refresh_token, http) is not None
        )
    if remaining != pending:
        _save_pending_revocations(remaining)
    if remaining:
        if any(record.endpoint is None for record in remaining):
            raise click.ClickException(
                "A previous gateway's revocation is unconfirmed. Its revocation details are invalid. "
                "The OS keychain still holds the refresh token."
            )
        if any(record.base_url is not None and not _gateway_url_allowed(record.base_url) for record in remaining):
            raise click.ClickException(
                f"A previous local HTTP gateway needs {_ALLOW_HTTP_GATEWAY}=1 for revocation. "
                "Verify the gateway and run lite logout again."
            )
        raise click.ClickException("A previous gateway's revocation is unconfirmed. Run lite logout again to retry.")


def _revocation_to_retry(login: SecretFound) -> _PendingRevocation | None:
    try:
        record: Final = _SAVED_LOGIN.validate_json(login.blob)
    except ValidationError:
        return None
    refresh_token: Final = record.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        return None
    # Revocation can still work if access-only metadata such as expiry is damaged.
    # A mismatched or unsafe endpoint must never receive the token.
    base_url: Final = record.get("base_url")
    client_id: Final = record.get("client_id")
    trusted_base: Final = (
        base_url
        if isinstance(base_url, str)
        and _valid_gateway_url(base_url)
        and gateway_urls_match(record.get("revocation_endpoint"), f"{base_url.rstrip('/')}/revoke")
        else None
    )
    return _PendingRevocation(
        base_url=trusted_base,
        client_id=client_id if isinstance(client_id, str) else "",
        refresh_token=refresh_token,
    )


def _recover_login() -> None:
    marker: Final = _state_marker()
    login: Final = _GATEWAY_LOGIN.read()
    if not isinstance(login, (SecretFound, SecretMissing)):
        raise click.ClickException(_RESTORE_KEYCHAIN)
    _check_legacy_keychain(marker, login)
    active: Final = _login_active()
    if isinstance(login, SecretMissing) and (active or not marker.exists()):
        return
    if active:
        raise click.ClickException("Run lite logout before recovering the local proxy login.")
    entry: Final = _revocation_to_retry(login) if isinstance(login, SecretFound) else None
    if entry is not None:
        pending: Final = _pending_revocations()
        if entry not in pending:
            _save_pending_revocations((*pending, entry))
    _set_signed_out(marker)
    if not isinstance(_LOCAL_KEY.write(secrets.token_urlsafe(32)), SecretStored):
        raise click.ClickException("Could not rotate the local proxy key in the OS keychain.")
    if not isinstance(_GATEWAY_LOGIN.erase(), SecretErased):
        raise click.ClickException("Could not remove the local proxy login from the OS keychain.")
    marker.unlink()
    click.echo("Previous gateway revocation is unconfirmed.", err=True)
    if entry is not None:
        if entry.endpoint is None:
            click.echo("The previous refresh token is still saved, but its revocation details are invalid.", err=True)
        else:
            click.echo("The previous refresh token is still saved for revocation. Run lite logout to retry.", err=True)


def _route_allowed(method: str, target: str) -> bool:
    path, separator, query = target.partition("?")
    if CLI_LOCAL_PROXY_ROUTE_METHODS.get(path) != method:
        return False
    if path != "/v1/models":
        # The Anthropic beta SDK appends this query to Messages requests.
        return not separator or (path == "/v1/messages" and query == "beta=true")
    if "#" in query:
        return False
    try:
        options: Final = parse_qsl(
            query, keep_blank_values=True, max_num_fields=len(CLI_LOCAL_PROXY_MODEL_LIST_OPTIONS)
        )
    except ValueError:
        return False
    return all(name in CLI_LOCAL_PROXY_MODEL_LIST_OPTIONS for name, _ in options)


def _check_legacy_keychain(marker: Path, login: SecretRead) -> None:
    if not isinstance(login, SecretMissing):
        return
    may_have_legacy_credentials: Final = marker.exists() or (
        _has_legacy_state(marker.parent) and not _logout_complete_marker().is_file()
    )
    if not may_have_legacy_credentials or _state_keychain_id().exists():
        return
    if not isinstance(_LOCAL_KEY.read(), SecretFound) and not isinstance(_PENDING_REVOCATIONS.read(), SecretFound):
        raise click.ClickException(_RESTORE_KEYCHAIN)


def _clear_current_login(marker: Path) -> bool | None:
    """Return None when there is no relay state to clear."""
    login: Final = _GATEWAY_LOGIN.read()
    if not marker.exists() and not _state_keychain_id().exists() and not _has_legacy_state(marker.parent):
        saved: Final = (login, _LOCAL_KEY.read(), _PENDING_REVOCATIONS.read())
        if not any(isinstance(result, SecretFound) for result in saved):
            if not (marker.parent / "relay.lock").exists() or all(
                isinstance(result, SecretMissing) for result in saved
            ):
                return None
            click.echo(
                "Could not check for local proxy credentials in your OS keychain. "
                "Restore access and run 'lite logout' again.",
                err=True,
            )
            return False
    # Retain the latest refresh token until the gateway confirms revocation.
    _set_signed_out(marker)
    _check_legacy_keychain(marker, login)
    record: Final = _parse_login(login)
    if record is not None:
        if _valid_gateway_url(record.base_url) and not _gateway_url_allowed(record.base_url):
            raise click.ClickException(
                "The local proxy is signed out. To revoke through a trusted local HTTP gateway, "
                f"set {_ALLOW_HTTP_GATEWAY}=1 and run lite logout again."
            )
        if _login_client_id(record) is None:
            raise click.ClickException(
                f"The local proxy is signed out, but its saved gateway login is invalid. {_RECOVER}"
            )
        with _oauth_session() as http:
            if revoke_stored_credential(record.model_dump(), http) is not None:
                raise click.ClickException(
                    "The local proxy is signed out, but the gateway did not confirm revocation. "
                    f"Run lite logout again. {_RECOVER}"
                )
        if not isinstance(_GATEWAY_LOGIN.erase(), SecretErased):
            raise click.ClickException("Could not remove the local proxy login from your OS keychain.")
    if not isinstance(_LOCAL_KEY.erase(), SecretErased):
        raise click.ClickException("Could not remove the local proxy key from your OS keychain. Run lite logout again.")
    return True


def clear_local_proxy_login() -> bool:
    """Sign out of the relay. Return false when an unmarked keychain could not be checked."""
    directory: Final = _state_directory()
    vaults: Final = (_GATEWAY_LOGIN, _LOCAL_KEY, _PENDING_REVOCATIONS)
    try:
        if not _has_private_state_directory(directory) and not any(
            isinstance(vault.read(), SecretFound) for vault in vaults
        ):
            return True
        with _lock("state", 15):
            complete: Final = _logout_complete_marker()
            marker: Final = _state_marker()
            if complete.is_file() and not marker.exists() and not _state_keychain_id().exists():
                return True
            try:
                cleared: Final = _clear_current_login(marker)
            except click.ClickException as current_error:
                try:
                    _retry_pending_revocations()
                except click.ClickException as pending_error:
                    raise click.ClickException(
                        f"{current_error.format_message()} {pending_error.format_message()}"
                    ) from None
                raise
            if cleared is None:
                return True
            if cleared:
                _retry_pending_revocations()
                marker.unlink(missing_ok=True)
                _state_keychain_id().unlink(missing_ok=True)
                write_private_bytes(str(complete), b"")
            return cleared
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            # Ordinary logout can leave a state lock even if the relay never started.
            with suppress(OSError):
                relay_entries: Final = {
                    _state_marker().name,
                    _state_keychain_id().name,
                    "relay.lock",
                    "run.lock",
                    "keychain-backend",
                    _logout_complete_marker().name,
                }
                if relay_entries.isdisjoint(entry.name for entry in directory.iterdir()) and not any(
                    isinstance(vault.read(), SecretFound) for vault in vaults
                ):
                    return True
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
        listener_tls: ssl.SSLContext | None = None,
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
        self.listener_tls = listener_tls
        self.now = now
        self.upstream_transport = upstream_transport
        self._workers = threading.BoundedSemaphore(_MAX_CONNECTIONS)
        self._body_budget_lock = threading.Lock()
        self._reserved_body_bytes = 0
        self._pending_login: CliTokenData | None = None

    def reserve_body_bytes(self, length: int) -> bool:
        with self._body_budget_lock:
            if self._reserved_body_bytes + length > _MAX_BUFFERED_BODY_BYTES:
                return False
            self._reserved_body_bytes += length
            return True

    def release_body_bytes(self, length: int) -> None:
        with self._body_budget_lock:
            self._reserved_body_bytes -= length

    @override
    def get_request(self) -> tuple[socket.socket, object]:
        accepted: Final[tuple[socket.socket, object]] = super().get_request()
        accepted[0].settimeout(_REQUEST_HEADER_TIMEOUT)
        return accepted

    @override
    def process_request(self, request: _ServerRequest, client_address: object) -> None:
        if not self._workers.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._workers.release()
            raise

    @override
    def process_request_thread(self, request: _ServerRequest, client_address: object) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._workers.release()

    @override
    def finish_request(self, request: _ServerRequest, client_address: object) -> None:
        listener_tls: Final = self.listener_tls
        if listener_tls is None:
            super().finish_request(request, client_address)
            return
        if not isinstance(request, socket.socket):
            return
        # Keep the TLS handshake in the worker and use the accepted socket's timeout.
        try:
            connection: Final = listener_tls.wrap_socket(request, server_side=True)
        except OSError:
            return
        with connection:
            super().finish_request(connection, client_address)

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
                key: Final = fresh_api_key_with_lock_held(
                    record.model_dump() if pending is None else pending,
                    self._save_gateway_login,
                    http,
                    reload=lambda: None,
                    now=self.now,
                    raise_on_invalid_grant=True,
                )
        except RefreshGrantRejected:
            return None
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
    connection: socket.socket

    def _abort_request(self) -> None:
        with suppress(OSError):
            self.connection.shutdown(socket.SHUT_RDWR)

    @override
    def handle(self) -> None:
        # A socket timeout alone resets on every read, including partial header lines.
        self._header_deadline = threading.Timer(_REQUEST_HEADER_TIMEOUT, self._abort_request)
        self._header_deadline.daemon = True
        self._header_deadline.start()
        try:
            super().handle()
        finally:
            self._header_deadline.cancel()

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
        self.send_header("Cache-Control", "no-store")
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

    def _read_body(self, length: int) -> bytes | None:
        if length == 0:
            return b""
        expired: Final = threading.Event()

        def abort_body() -> None:
            expired.set()
            self._abort_request()

        deadline: Final = threading.Timer(_REQUEST_BODY_TIMEOUT, abort_body)
        deadline.daemon = True
        deadline.start()
        try:
            body: Final = self.rfile.read(length)
        except OSError:
            return None
        finally:
            deadline.cancel()
            # If the timer already fired, wait for shutdown before contacting the gateway.
            deadline.join()
        if expired.is_set() or len(body) != length:
            return None
        return body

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
        self._header_deadline.cancel()
        lengths: Final = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers or len(lengths) > 1:
            self._error(400, "Unsupported request body.")
            return
        content_length: Final = lengths[0] if lengths else "0"
        if not content_length.isascii() or not content_length.isdecimal() or len(content_length) > 10:
            self._error(400, "Unsupported request body.")
            return
        length: Final = int(content_length)
        if length > _MAX_BODY_BYTES:
            self._error(413, "Request body too large.")
            return
        relay: Final = self.relay
        if not relay.reserve_body_bytes(length):
            self._error(503, "The local proxy request buffer is full. Retry the request.")
            return
        try:
            self._forward_body(target, length)
        finally:
            relay.release_body_bytes(length)

    def _forward_body(self, target: str, length: int) -> None:
        body: Final = self._read_body(length)
        if body is None:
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
                self.send_header("Cache-Control", "no-store")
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
@click.option("--recover-login", is_flag=True, help="Sign in again after logout could not revoke.")
@click.option(
    "--disable-tls-required",
    is_flag=True,
    help="Serve the local endpoint without TLS on a trusted single-user machine.",
)
@click.option(
    "--tls-cert",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="PEM certificate for 127.0.0.1 that your editor trusts.",
)
@click.option(
    "--tls-key",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Private PEM key for the local certificate.",
)
@click.pass_context
def local_proxy(
    ctx: click.Context,
    port: int,
    show_key: bool,
    recover_login: bool,
    disable_tls_required: bool,
    tls_cert: Path | None,
    tls_key: Path | None,
) -> None:
    """Serve a local endpoint for Copilot using a scoped gateway PKCE login.

    This command is temporary. It exists for clients such as Copilot Desktop
    that only accept a static API key, and it will be deprecated and then
    unsupported once those clients can refresh gateway credentials on their own.

    Before setting LITELLM_ENABLE_CLI_LOCAL_PROXY=true, upgrade all gateway
    replicas and use shared Redis with no eviction. Redis persistence and
    failover must preserve acknowledged writes.
    The relay is available on macOS and Linux with a supported OS keychain.
    Run with --show-key on first setup, then paste the printed URL and key
    into your client's provider settings. Add /chat/completions to the URL
    if the client asks for a full Chat Completions endpoint. Keep this command
    running while you use it.

    Pass --tls-cert and --tls-key and configure the editor to trust the
    certificate. On a trusted single-user machine, --disable-tls-required
    serves the local endpoint without TLS. For a trusted local development
    gateway, set LITELLM_CLI_LOCAL_PROXY_ALLOW_HTTP_GATEWAY=1 for startup and
    logout.

    The gateway uses the account and team you approve in the browser.
    The local key stays the same through token renewal and relay restarts.
    If the gateway login expires after inactivity, run lite logout,
    then restart with --show-key to sign in and update the key in your client.
    Signing in again is also necessary if a refresh completes but its response is lost.
    If logout cannot revoke a previous login, pass the gateway's --base-url
    before local-proxy and run with --recover-login --show-key.
    Update the key in your client after you sign in.
    """
    if sys.platform == "win32":
        raise click.ClickException("The local proxy requires macOS or Linux with an OS keychain.")
    options: Final = cli_context_obj(ctx)
    listener_tls: Final = _listener_tls(tls_cert, tls_key)
    if listener_tls is None and not disable_tls_required:
        raise click.UsageError("Pass --tls-cert and --tls-key, or use --disable-tls-required on a trusted machine.")
    if recover_login and (
        ctx.find_root().get_parameter_source("base_url") != ParameterSource.COMMANDLINE
        or not _gateway_url_allowed(options["base_url"])
    ):
        raise click.ClickException("Pass the gateway URL with --base-url before local-proxy.")
    try:
        # Keep an existing legacy lock, but a fresh lock must not imply that older
        # credentials were saved if this start fails before the keychain can be read.
        directory: Final = _state_directory()
        has_legacy_lock: Final = _has_private_state_directory(directory) and (directory / "run.lock").exists()
        lock_name: Final = "run" if has_legacy_lock else "relay"
        with _lock(lock_name, 0):
            with _lock("state", 15):
                if recover_login:
                    _recover_login()
                marker: Final = _state_marker()
                stored: Final = _GATEWAY_LOGIN.read()
                _check_legacy_keychain(marker, stored)
                saved: Final = _parse_login(stored)
                if (saved is not None or marker.exists()) and not _login_active():
                    raise click.ClickException(f"{_RELOGIN} {_RECOVER}")
                local_key: Final = _key(_LOCAL_KEY, reuse=saved is not None)
                _logout_complete_marker().unlink(missing_ok=True)
                if saved is None:
                    marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    write_private_bytes(str(marker), b"")
            if (
                saved is not None
                and options.get("base_url_explicit")
                and not gateway_urls_match(options["base_url"], saved.base_url)
            ):
                raise click.ClickException("Run lite logout before switching the local proxy to another gateway.")
            login: Final = _login(ctx) if saved is None else saved
            if _valid_gateway_url(login.base_url) and not _gateway_url_allowed(login.base_url):
                raise click.ClickException(
                    f"Use an HTTPS gateway or set {_ALLOW_HTTP_GATEWAY}=1 for a trusted local HTTP gateway."
                )
            client_id: Final = _login_client_id(login)
            if client_id is None:
                raise click.ClickException(_RELOGIN)
            with LocalProxyServer(
                port,
                login.base_url.rstrip("/"),
                local_key,
                client_id,
                _GATEWAY_LOGIN,
                ssl.create_default_context(),
                listener_tls=listener_tls,
            ) as server:
                click.echo(_TEMPORARY_NOTICE, err=True)
                if listener_tls is None:
                    click.echo("Use HTTP only on a trusted single-user machine.", err=True)
                scheme: Final = "http" if listener_tls is None else "https"
                click.echo(f"Copilot base URL: {scheme}://127.0.0.1:{port}/v1")
                if show_key:
                    click.echo(f"Copilot API key: {local_key}")
                server.serve_forever()
    except Timeout:
        raise click.ClickException("A local proxy is already running or its login is busy.") from None
    except OSError:
        raise click.ClickException("Could not start the local proxy. Check the port and CLI directory.") from None
    except KeyboardInterrupt:
        pass


def _listener_tls(cert: Path | None, key: Path | None) -> ssl.SSLContext | None:
    if cert is None and key is None:
        return None
    if cert is None or key is None:
        raise click.UsageError("Pass both --tls-cert and --tls-key to enable local HTTPS.")
    tls: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        # An encrypted or unreadable key should fail without prompting on stdin.
        tls.load_cert_chain(cert, key, password=lambda: b"")
    except OSError:
        raise click.ClickException("Could not load the local TLS certificate and private key.") from None
    return tls


def _login_client_id(login: CliTokenRecord) -> str | None:
    if not _gateway_url_allowed(login.base_url) or not login.refresh_token or login.expires_at is None:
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
    if not _gateway_url_allowed(base_url):
        raise click.ClickException(
            f"Use an HTTPS gateway or set {_ALLOW_HTTP_GATEWAY}=1 for a trusted local HTTP gateway."
        )
    with _oauth_session() as http:
        grant: Final = run_pkce_login(base_url, http, echo=click.echo, inference_only=True)
        if isinstance(grant, PkceFailure):
            raise click.ClickException("Gateway sign-in failed. Check the URL, local proxy setting, and shared Redis.")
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
