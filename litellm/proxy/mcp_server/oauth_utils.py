"""Shared helpers for the MCP OAuth authorization endpoints
(BYOK + discoverable / pass-through OAuth proxy)."""

import asyncio
import json
import os
import re
import ssl
import time
from collections.abc import Collection, Iterable, Mapping, Set
from dataclasses import dataclass
from ipaddress import ip_address
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, NoReturn, Protocol, TypeAlias, TypedDict
from urllib.parse import ParseResult, parse_qsl, urlencode, urlparse, urlsplit, urlunparse, urlunsplit

import httpcore2 as httpcore
import httpx2 as httpx
from fastapi import HTTPException, Request
from starlette.types import Scope

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.url_utils import SSRFError, async_validate_outbound_url, has_http_origin
from litellm.proxy.auth.ip_address_utils import IPAddressUtils
from litellm.proxy.mcp_server.auth.token_endpoint_auth import (
    TokenEndpointClientAuth,
    build_token_endpoint_client_auth,
    normalize_token_endpoint_auth_method,
)
from litellm.proxy.mcp_server.outbound_credentials.sso_assertion_store import (
    GOOGLE_REFRESH_TOKEN_PARAMS,
)
from litellm.proxy.middleware.per_request_root_path_middleware import get_request_root_path

if TYPE_CHECKING:
    from litellm.types.mcp_server.mcp_server_manager import MCPServer


async def validate_discovered_oauth_endpoint(url: str) -> tuple[str, ...]:
    return await async_validate_outbound_url(url)


def should_follow_mcp_oauth_redirects() -> bool:
    """Follow redirects on MCP OAuth POSTs only when URL validation is explicitly disabled."""
    import litellm  # noqa: PLC0415  # load proxy settings after initialization

    return not bool(getattr(litellm, "user_url_validation", True))


async def validate_trusted_oauth_endpoint(
    url: str,
    *,
    configured_urls: Collection[str] = (),
) -> tuple[str, ...]:
    if has_http_origin(url) and url in configured_urls:
        return ()
    return await validate_discovered_oauth_endpoint(url)


ADMIN_CONFIGURED_OAUTH_URLS_KEY: Final = "_admin_configured_oauth_urls"
ADMIN_CONFIGURED_OAUTH_URL_FIELDS: Final = (
    "token_url",
    "registration_url",
    "token_exchange_endpoint",
    "id_jag_resource_token_endpoint",
)


def strip_admin_oauth_url_trust(
    mcp_info: dict[str, object] | None,
) -> dict[str, object] | None:  # mutable-ok: MCP payloads own and update this dictionary
    if not isinstance(mcp_info, dict) or ADMIN_CONFIGURED_OAUTH_URLS_KEY not in mcp_info:
        return mcp_info
    cleaned: Final = dict(mcp_info)
    cleaned.pop(ADMIN_CONFIGURED_OAUTH_URLS_KEY, None)
    return cleaned


def admin_trusted_oauth_urls_from_info(mcp_info: Mapping[str, object] | None) -> Mapping[str, str]:
    if not isinstance(mcp_info, Mapping):
        return {}
    raw: Final = as_str_mapping(mcp_info.get(ADMIN_CONFIGURED_OAUTH_URLS_KEY))
    if raw is None:
        return {}
    return {
        field: val
        for field in ADMIN_CONFIGURED_OAUTH_URL_FIELDS
        if isinstance((val := raw.get(field)), str) and bool(val)
    }


def _payload_oauth_url(payload: object, field: str) -> str | None:
    direct: Final[object] = getattr(payload, field, None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    creds: Final[object] = getattr(payload, "credentials", None)
    try:
        decoded: Final[object] = json.loads(creds) if isinstance(creds, str) else creds
    except (ValueError, TypeError):
        return None
    values: Final = as_str_mapping(decoded)
    value: Final = values.get(field) if values is not None else None
    return (value.strip() or None) if isinstance(value, str) else None


def stamp_admin_oauth_url_trust(
    mcp_info: dict[str, object] | None,  # mutable-ok: preserve the payload dictionary when unchanged
    *,
    payload: object,
    existing_mcp_info: Mapping[str, object] | None = None,
    existing_record: object | None = None,
    fields_set: Set[str] | None = None,
) -> dict[str, object] | None:  # mutable-ok: MCP payloads own and update this dictionary
    trusted: Final = dict(admin_trusted_oauth_urls_from_info(existing_mcp_info)) if fields_set is not None else {}
    creds_map: Final = as_str_mapping(getattr(payload, "credentials", None))
    creds_set: Final = fields_set is None or "credentials" in fields_set
    for field in ADMIN_CONFIGURED_OAUTH_URL_FIELDS:
        in_creds = field in ("token_exchange_endpoint", "id_jag_resource_token_endpoint")
        cred_key_sent = in_creds and creds_set and creds_map is not None and field in creds_map
        if fields_set is not None and field not in fields_set and not cred_key_sent:
            continue
        cleaned_val = _payload_oauth_url(payload, field)
        if cleaned_val:
            if (
                existing_record is not None
                and trusted.get(field) != cleaned_val
                and _payload_oauth_url(existing_record, field) == cleaned_val
            ):
                continue
            trusted[field] = cleaned_val
        else:
            trusted.pop(field, None)
    base: Final = strip_admin_oauth_url_trust(mcp_info)
    if not trusted:
        return base
    updated: Final = dict(base) if isinstance(base, dict) else {}
    updated[ADMIN_CONFIGURED_OAUTH_URLS_KEY] = trusted
    return updated


async def validate_mcp_oauth_endpoint(
    url: str, server: "MCPServer | None", kind: Literal["registration", "token"]
) -> tuple[str, ...]:
    field: Final = "registration_url" if kind == "registration" else "token_url"
    configured_urls: Final = list[str]()
    if server is not None:
        configured: Final = getattr(
            server,
            "configured_registration_url" if kind == "registration" else "configured_token_url",
            None,
        )
        if configured and getattr(server, "oauth_endpoints_from_config", False) is True:
            configured_urls.append(configured)
        admin_trusted: Final = as_str_mapping(getattr(server, "admin_trusted_oauth_urls", None))
        trusted_url: Final = admin_trusted.get(field) if admin_trusted is not None else None
        if isinstance(trusted_url, str) and trusted_url:
            configured_urls.append(trusted_url)
    return await validate_trusted_oauth_endpoint(
        url,
        configured_urls=tuple(configured_urls),
    )


_SocketOption: TypeAlias = tuple[int, int, int] | tuple[int, int, bytes | bytearray] | tuple[int, int, None, int]
_HAPPY_EYEBALLS_DELAY_SECONDS: Final = 0.25


class _PinnedAsyncNetworkBackend(httpcore.AsyncNetworkBackend):
    """Dial only the pre-validated IP addresses resolved during SSRF validation."""

    def __init__(
        self,
        *,
        expected_host: str,
        pinned_ips: tuple[str, ...],
        inner: httpcore.AsyncNetworkBackend | None = None,
        happy_eyeballs_delay: float = _HAPPY_EYEBALLS_DELAY_SECONDS,
    ) -> None:
        self._expected_host: Final = expected_host.lower().rstrip(".")
        self._pinned_ips: Final = pinned_ips
        self._inner: Final = inner or self._default_backend()
        self._happy_eyeballs_delay: Final = happy_eyeballs_delay

    @staticmethod
    def _default_backend() -> httpcore.AsyncNetworkBackend:
        backend: Final[object] = httpcore.AnyIOBackend()
        if isinstance(backend, httpcore.AsyncNetworkBackend):
            return backend
        raise TypeError("Expected an asynchronous HTTP backend")

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[_SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        if host.lower().rstrip(".") != self._expected_host:
            raise SSRFError(f"Unexpected connection host '{host}' for pinned endpoint")
        if not self._pinned_ips:
            raise SSRFError(f"No pinned addresses available for '{host}'")
        if len(self._pinned_ips) == 1:
            return await self._inner.connect_tcp(
                host=self._pinned_ips[0],
                port=port,
                timeout=timeout,
                local_address=local_address,
                socket_options=socket_options,
            )

        return await self._race_addresses(port, timeout, local_address, socket_options)

    async def _race_addresses(
        self,
        port: int,
        timeout: float | None,
        local_address: str | None,
        socket_options: Iterable[_SocketOption] | None,
    ) -> httpcore.AsyncNetworkStream:
        deadline: Final[float | None] = (time.monotonic() + timeout) if timeout is not None else None
        remaining_ips: Final = list(self._pinned_ips)
        pending: Final = set[asyncio.Task[httpcore.AsyncNetworkStream]]()
        winner: httpcore.AsyncNetworkStream | None = None  # rebind-ok: first successful connection wins
        last_exc: Exception | None = None  # rebind-ok: report the last failed dial

        def _remaining_timeout() -> float | None:
            if deadline is None:
                return None
            return max(0.0, deadline - time.monotonic())

        def _start_next() -> None:
            ip: Final = remaining_ips.pop(0)
            pending.add(
                asyncio.create_task(
                    self._inner.connect_tcp(
                        host=ip,
                        port=port,
                        timeout=_remaining_timeout(),
                        local_address=local_address,
                        socket_options=socket_options,
                    )
                )
            )

        try:
            _start_next()
            while pending:
                rem = _remaining_timeout()
                if rem is not None and rem <= 0:
                    break
                if remaining_ips:
                    wait_for = min(self._happy_eyeballs_delay, rem) if rem is not None else self._happy_eyeballs_delay
                else:
                    wait_for = rem

                done, _ = await asyncio.wait(pending, timeout=wait_for, return_when=asyncio.FIRST_COMPLETED)
                pending.difference_update(done)
                for task in done:
                    exc = task.exception()
                    if exc is None:
                        stream = task.result()
                        if winner is None:
                            winner = stream
                        else:
                            await stream.aclose()
                    elif isinstance(exc, Exception):
                        last_exc = exc

                if winner is not None:
                    return winner

                if remaining_ips and (not done or not pending):
                    _start_next()
        finally:
            await self._close_pending(pending)

        if last_exc is not None:
            raise last_exc
        raise httpcore.ConnectTimeout("Timed out connecting to pinned OAuth endpoint")

    @staticmethod
    async def _close_pending(pending: Set[asyncio.Task[httpcore.AsyncNetworkStream]]) -> None:
        for task in pending:
            task.cancel()
        if pending:
            results: Final = await asyncio.gather(*pending, return_exceptions=True)
            for result in results:
                if isinstance(result, httpcore.AsyncNetworkStream):
                    await result.aclose()

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[_SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        raise SSRFError("Unix domain socket connections are not allowed for pinned OAuth endpoints")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _PinnedAsyncHTTPTransport(httpx.AsyncHTTPTransport):
    """Direct httpx transport that pins TCP connects to validated IPs while preserving Host and TLS SNI."""

    def __init__(
        self,
        *,
        expected_host: str,
        pinned_ips: tuple[str, ...],
        ssl_context: ssl.SSLContext,
        http2: bool = False,
        local_address: str | None = None,
    ) -> None:
        super().__init__(verify=ssl_context, http2=http2, local_address=local_address)
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context,
            http1=True,
            http2=http2,
            local_address=local_address,
            network_backend=_PinnedAsyncNetworkBackend(
                expected_host=expected_host,
                pinned_ips=pinned_ips,
            ),
        )


class _BracketedHostURL(httpx.URL):
    """httpcore builds CONNECT targets from raw_host, which httpx leaves unbracketed."""

    @property
    def raw_host(self) -> bytes:
        return b"[" + super().raw_host + b"]"


class _HostnameTLSStream(httpcore.AsyncNetworkStream):
    """Checks TLS against the hostname when a proxied request was addressed to one of its pinned IPs."""

    def __init__(
        self, inner: httpcore.AsyncNetworkStream, *, pinned_hosts: frozenset[str], expected_host: str, rename: bool
    ) -> None:
        self._inner: Final = inner
        self._pinned_hosts: Final = pinned_hosts
        self._expected_host: Final = expected_host
        self._rename: Final = rename

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return await self._inner.read(max_bytes, timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        await self._inner.write(buffer, timeout)

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        rename: Final = self._rename and server_hostname in self._pinned_hosts
        stream: Final = await self._inner.start_tls(
            ssl_context, self._expected_host if rename else server_hostname, timeout
        )
        return _HostnameTLSStream(
            stream, pinned_hosts=self._pinned_hosts, expected_host=self._expected_host, rename=True
        )

    def get_extra_info(self, info: str) -> object:
        return self._inner.get_extra_info(info)


class _HostnameTLSNetworkBackend(httpcore.AsyncNetworkBackend):
    def __init__(
        self,
        inner: httpcore.AsyncNetworkBackend,
        *,
        pinned_hosts: frozenset[str],
        expected_host: str,
        tls_to_proxy: bool,
    ) -> None:
        self._inner: Final = inner
        self._pinned_hosts: Final = pinned_hosts
        self._expected_host: Final = expected_host
        self._tls_to_proxy: Final = tls_to_proxy

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[_SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        stream: Final = await self._inner.connect_tcp(
            host, port, timeout=timeout, local_address=local_address, socket_options=socket_options
        )
        # An https proxy's own handshake comes first on this stream and keeps the proxy's name.
        return _HostnameTLSStream(
            stream, pinned_hosts=self._pinned_hosts, expected_host=self._expected_host, rename=not self._tls_to_proxy
        )

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _PinnedProxyTransport(httpx.AsyncBaseTransport):
    """Tunnels https through an env proxy to a validated IP while TLS keeps the hostname.

    Plain http keeps the hostname in the absolute request target: the proxy rebuilds Host from it (RFC 9112 3.2.2).
    """

    def __init__(
        self, proxy_transport: httpx.AsyncBaseTransport, *, pinned_ips: tuple[str, ...], expected_host: str
    ) -> None:
        pool: Final[object] = getattr(proxy_transport, "_pool", None)
        if not isinstance(pool, httpcore.AsyncConnectionPool):
            raise TypeError("Expected an HTTP proxy connection pool")
        # SOCKS reads an unbracketed IPv6 host as an address; bracketed, it would be sent as a domain name.
        self._bracket_ipv6: Final = isinstance(pool, httpcore.AsyncHTTPProxy)
        pool._network_backend = _HostnameTLSNetworkBackend(  # pyright: ignore[reportPrivateUsage]  # httpcore has no public backend setter
            pool._network_backend,  # pyright: ignore[reportPrivateUsage]  # wrap the original proxy backend
            pinned_hosts=frozenset(f"[{ip}]" if ":" in ip and self._bracket_ipv6 else ip for ip in pinned_ips),
            expected_host=expected_host,
            tls_to_proxy=isinstance(pool, httpcore.AsyncHTTPProxy) and pool._proxy_url.scheme == b"https",  # pyright: ignore[reportPrivateUsage]  # preserve proxy TLS identity
        )
        self._proxy_transport: Final = proxy_transport
        self._pinned_ips: Final = tuple(sorted(pinned_ips, key=lambda ip: ":" in ip))

    async def _send(self, request: httpx.Request, ip: str) -> httpx.Response:
        pinned_request: Final = httpx.Request(
            request.method, request.url, headers=request.headers, stream=request.stream, extensions=request.extensions
        )
        pinned_url: Final = request.url.copy_with(host=ip)
        pinned_request.url = _BracketedHostURL(str(pinned_url)) if ":" in ip and self._bracket_ipv6 else pinned_url
        return await self._proxy_transport.handle_async_request(pinned_request)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.scheme != "https":
            return await self._proxy_transport.handle_async_request(request)
        for ip in self._pinned_ips[:-1]:
            try:
                return await self._send(request, ip)
            except httpx.ProxyError:
                continue  # the proxy refused the tunnel before anything reached the endpoint
        return await self._send(request, self._pinned_ips[-1])

    async def aclose(self) -> None:
        await self._proxy_transport.aclose()


def _pin_proxy_mounts(
    mounts: Mapping[str, httpx.AsyncBaseTransport | None] | None, *, pinned_ips: tuple[str, ...], expected_host: str
) -> Mapping[str, httpx.AsyncBaseTransport | None] | None:
    if mounts is None:
        return None
    return {
        pattern: None
        if proxy is None
        else _PinnedProxyTransport(proxy, pinned_ips=pinned_ips, expected_host=expected_host)
        for pattern, proxy in mounts.items()
    }


def _select_pinned_ips(pinned_ips: tuple[str, ...], *, force_ipv4: bool) -> tuple[str, ...]:
    if not force_ipv4:
        return pinned_ips
    ipv4_only: Final = tuple(ip for ip in pinned_ips if ":" not in ip)
    return ipv4_only or pinned_ips


class _OAuthClient(Protocol):
    async def post(
        self,
        url: str,
        *,
        headers: Mapping[str, object] | None = None,
        data: Mapping[str, object] | str | bytes | None = None,
        json: object = None,
        follow_redirects: bool = False,
    ) -> httpx.Response: ...


class _OAuthPostOptions(TypedDict, total=False):
    headers: Mapping[str, object]  # writable-ok: build POST options only for supplied fields
    data: Mapping[str, object] | str | bytes  # writable-ok: build POST options only for supplied fields
    json: object  # writable-ok: build POST options only for supplied fields
    follow_redirects: bool  # writable-ok: build POST options only for supplied fields


async def post_mcp_oauth_endpoint(
    client: _OAuthClient,
    url: str,
    *,
    pinned_ips: tuple[str, ...] = (),
    headers: Mapping[str, object] | None = None,
    data: Mapping[str, object] | str | bytes | None = None,
    json: object = None,
    follow_redirects: bool = False,
) -> httpx.Response:
    """POST to an MCP OAuth endpoint, pinning direct TCP connects to ``pinned_ips`` when validated."""
    post_kwargs: Final[_OAuthPostOptions] = {"follow_redirects": follow_redirects}
    if headers is not None:
        post_kwargs["headers"] = headers
    if data is not None:
        post_kwargs["data"] = data
    if json is not None:
        post_kwargs["json"] = json

    from litellm.llms.custom_httpx.http_handler import (  # noqa: PLC0415  # load proxy settings after initialization
        AsyncHTTPHandler,
        get_ssl_configuration,
        http2_enabled,
    )

    if not pinned_ips or not isinstance(client, AsyncHTTPHandler):
        return await client.post(url, **post_kwargs)

    # Preserve custom/mock transports (e.g., httpx.MockTransport) that do not open real sockets.
    inner_transport: Final = getattr(getattr(client, "client", None), "_transport", None)
    if inner_transport is not None and not (
        isinstance(inner_transport, httpx.AsyncHTTPTransport)
        or type(inner_transport).__name__ == "LiteLLMAiohttpTransport"
    ):
        return await client.post(url, **post_kwargs)

    import litellm  # noqa: PLC0415  # load proxy settings after initialization
    from litellm.secret_managers.main import str_to_bool  # noqa: PLC0415  # load proxy settings after initialization

    raw_host: Final = httpx.URL(url).raw_host
    expected_host: Final = raw_host.decode("ascii") if raw_host else ""
    if not expected_host:
        raise SSRFError("URL has no hostname")

    force_ipv4: Final = bool(getattr(litellm, "force_ipv4", False))
    effective_ips: Final = _select_pinned_ips(pinned_ips, force_ipv4=force_ipv4)
    ssl_context: Final = httpx.create_ssl_context(
        verify=get_ssl_configuration(cached=False),
        cert=os.getenv("SSL_CERTIFICATE", litellm.ssl_certificate),
    )
    h2: Final = http2_enabled()
    use_env_proxies: Final = not (
        AsyncHTTPHandler.should_use_aiohttp_transport()
        and (
            bool(getattr(litellm, "disable_aiohttp_trust_env", False))
            or str_to_bool(os.getenv("DISABLE_AIOHTTP_TRUST_ENV", "False")) is True
        )
    )
    transport: Final = _PinnedAsyncHTTPTransport(
        expected_host=expected_host,
        pinned_ips=effective_ips,
        ssl_context=ssl_context,
        http2=h2,
        local_address="0.0.0.0" if force_ipv4 else None,
    )
    mounts: Final = _pin_proxy_mounts(
        AsyncHTTPHandler.create_httpx_proxy_mounts(transport, verify=ssl_context, cert=None)
        if use_env_proxies
        else None,
        pinned_ips=effective_ips,
        expected_host=expected_host,
    )
    async with client.isolated_transport(
        transport, mounts=mounts, ssl_context=ssl_context, http2=h2, trust_env=use_env_proxies
    ) as pinned:
        return await pinned.post(url, **post_kwargs)


# RFC 6749 §5.1 / OAuth 2.1 draft-15 §4.1.3: token-endpoint responses
# must not be cached — both success and error bodies may reveal secrets.
TOKEN_NO_CACHE_HEADERS: Final = {"Cache-Control": "no-store", "Pragma": "no-cache"}

# Stripped from netloc before same-origin comparison so
# ``llm.example.com`` matches ``llm.example.com:443`` (load balancers
# routinely set X-Forwarded-Port: 443 even when the client URL has no
# explicit port, which would otherwise break a literal netloc compare).
_DEFAULT_PORTS: Final = {"http": 80, "https": 443}

# Sentinel ``upstream_resource`` value meaning "derive the RFC 8707 resource identifier from the
# server's own url". RFC 8707 requires an absolute URI, so this can never be a real resource value.
UPSTREAM_RESOURCE_AUTO: Final = "auto"

# Env var for ops to allowlist additional redirect_uri origins beyond
# same-origin + loopback — needed for first-party OAuth clients hosted
# on sister domains (e.g. a web app on app.example.com registering as
# an OAuth client of the MCP proxy on llm.example.com). Comma-separated;
# each entry is ``host`` or ``host:port``; a ``*.`` prefix matches any
# subdomain. HTTPS only.
_TRUSTED_REDIRECT_ORIGINS_ENV: Final = "MCP_TRUSTED_REDIRECT_ORIGINS"

# Comma-separated private-use URI allowlist for native MCP clients.
# A trailing ``*`` is a prefix match; end the prefix with ``/`` (e.g.
# ``myapp://host/oauth/*``) so ``.../oauth/callback*`` does not also
# match ``.../oauth/callback-2``.
_TRUSTED_NATIVE_REDIRECT_URIS_ENV: Final = "MCP_TRUSTED_NATIVE_REDIRECT_URIS"

# Default allowlist for trusted native redirect URIs.
_DEFAULT_NATIVE_REDIRECT_URIS: Final[list[str]] = [
    "cursor://anysphere.cursor-mcp/oauth/callback",
]

_NO_PARAMS: Final = MappingProxyType[str, str]({})
_OFFLINE_ACCESS_PARAMS: Final = MappingProxyType(
    {
        "accounts.google.com": GOOGLE_REFRESH_TOKEN_PARAMS,
        "www.dropbox.com": MappingProxyType({"token_access_type": "offline"}),
    }
)

_warned_invalid_proxy_base_url: str | None = None


def _oauth_invalid_request(
    error_description: str,
    *,
    hint: str | None = None,
    **extra: object,
) -> NoReturn:
    """Raise ``invalid_request`` (RFC 6749) with a debuggable description.

    FastAPI serializes ``detail`` as JSON. Callers still see ``error``:
    ``invalid_request``; ``error_description`` and ``hint`` explain what
    failed and how to fix it (e.g. reverse-proxy / PROXY_BASE_URL issues).
    """
    detail: Final[dict[str, object]] = {
        "error": "invalid_request",
        "error_description": error_description,
    }
    if hint:
        detail["hint"] = hint
    detail.update(extra)
    raise HTTPException(status_code=400, detail=detail)


def _origin_label(scheme: str, netloc: str) -> str:
    """Human-readable origin for error messages (scheme + host[:port])."""
    return f"{scheme}://{netloc}" if netloc else f"{scheme}://"


def redact_mcp_resource_url(url: str | None) -> str | None:
    """Reduce an MCP server URL to its origin (scheme + host + port) for logging.

    Everything else is dropped: userinfo (``user:pass@``), the query string, the
    fragment, and the path, because hosted MCP servers routinely embed the
    credential in the path (e.g. ``/mcp/s/<token>``) and this value is persisted
    in spend-log metadata that a caller who can invoke the tool can read back.
    Returns None when the URL has no host to identify (nothing safe to log).
    """
    if not isinstance(url, str) or not url:
        return None
    try:
        parts: Final = urlsplit(url)
        hostname: Final = parts.hostname
        port: Final = parts.port
    except ValueError:
        return None
    if not hostname:
        return None
    netloc: Final = f"{hostname}:{port}" if port else hostname
    return urlunsplit((parts.scheme, netloc, "", "", "")) or None


_redact_mcp_resource_url: Final = redact_mcp_resource_url


def build_upstream_authorize_url(authorization_url: str, params: Mapping[str, str]) -> str:
    parsed: Final = urlparse(authorization_url)
    provider_defaults: Final = _OFFLINE_ACCESS_PARAMS.get(parsed.hostname or "", _NO_PARAMS)
    merged: Final = {**provider_defaults, **dict(parse_qsl(parsed.query)), **params}
    return urlunparse(parsed._replace(query=urlencode(merged)))


MCP_WILDCARD_SCOPE: Final = "mcp_all"


def asks_for_wildcard(scope: str | None) -> bool:
    return MCP_WILDCARD_SCOPE in (scope or "").split()


def proxy_base_url_from_env() -> str | None:
    """The gateway's fixed public URL from ``PROXY_BASE_URL``, ``None`` when unset or malformed."""
    return _resolve_proxy_base_url_env()


def _resolve_proxy_base_url_env() -> str | None:
    global _warned_invalid_proxy_base_url
    configured: Final = os.environ.get("PROXY_BASE_URL", "").strip()
    if not configured:
        return None
    parsed: Final = urlparse(configured)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        normalized: Final = urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))
        return normalized.rstrip("/")
    if _warned_invalid_proxy_base_url != configured:
        verbose_logger.warning(
            "PROXY_BASE_URL=%r is not a valid http(s) URL (missing scheme "
            "or host) and will be ignored for MCP OAuth origin resolution. "
            "Set it to a full URL like https://litellm.example.com.",
            configured,
        )
        _warned_invalid_proxy_base_url = configured
    return None


def configured_proxy_base_url() -> str | None:
    """The operator-configured public origin (``PROXY_BASE_URL``), or None when the gateway only
    knows itself through the current request's Host and forwarded headers."""
    return _resolve_proxy_base_url_env()


CIMD_METADATA_PATH: Final = "/oauth/client-metadata.json"


def get_cimd_document_url() -> str | None:
    try:
        configured: Final = _resolve_proxy_base_url_env()
        parsed: Final = urlparse(configured or "")
    except ValueError:
        return None
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None or parsed.password is not None:
        return None
    return f"{configured}{CIMD_METADATA_PATH}"


def _can_use_cimd(server: "MCPServer") -> bool:
    return (
        server.is_gateway_managed_oauth2
        and server.needs_user_oauth_token
        and not server.client_id
        and not server.client_secret
        and server.token_endpoint_auth_method != "client_secret_basic"
    )


def needs_cimd_discovery(server: "MCPServer") -> bool:
    """Resolve unknown client metadata support even when OAuth endpoints are configured."""
    return (
        getattr(server, "client_id_metadata_document_supported", False) is None
        and _can_use_cimd(server)
        and get_cimd_document_url() is not None
    )


def _deployment_prefers_cimd() -> bool:
    from litellm.proxy.proxy_server import general_settings

    return general_settings.get("mcp_prefer_client_id_metadata_document") is True


def _dynamic_registration_takes_precedence(server: "MCPServer") -> bool:
    return server.effective_registration_url is not None and not _deployment_prefers_cimd()


def get_cimd_client_id(server: "MCPServer") -> str | None:
    if getattr(server, "client_id_metadata_document_supported", False) is not True or not _can_use_cimd(server):
        return None
    if _dynamic_registration_takes_precedence(server):
        return None
    return get_cimd_document_url()


BYOK_RESOURCE_METADATA_PATH: Final = "/v1/mcp/oauth/protected-resource"


def get_byok_www_authenticate() -> str:
    base_url: Final = _resolve_proxy_base_url_env() or get_request_root_path().rstrip("/")
    return f'Bearer resource_metadata="{base_url}{BYOK_RESOURCE_METADATA_PATH}"'


def _is_url_netloc(netloc: str) -> bool:
    try:
        urlsplit(f"//{netloc}")
    except ValueError:
        return False
    return True


def get_request_base_url(request: Request) -> str:
    """
    Get the base URL for the request, considering X-Forwarded-* headers.

    Resolution order: ``PROXY_BASE_URL`` env var, then X-Forwarded-* when
    the caller is a trusted proxy (``use_x_forwarded_for`` enabled AND
    caller in ``mcp_trusted_proxy_ranges``), otherwise the request's
    literal ``base_url``. Untrusted callers cannot poison OAuth-discovery
    / redirect_uri values by injecting headers.
    """
    configured: Final = _resolve_proxy_base_url_env()
    if configured:
        return configured

    base_url: Final = str(request.base_url).rstrip("/")
    parsed: Final = urlparse(base_url)

    if not IPAddressUtils.is_request_from_trusted_proxy(request):
        return base_url

    x_forwarded_proto: Final = request.headers.get("X-Forwarded-Proto")
    x_forwarded_host: Final = request.headers.get("X-Forwarded-Host")
    x_forwarded_port: Final = request.headers.get("X-Forwarded-Port")

    scheme: Final = x_forwarded_proto if x_forwarded_proto else parsed.scheme

    if x_forwarded_host and _is_url_netloc(x_forwarded_host):
        # X-Forwarded-Host may already include port (e.g., "example.com:8080")
        if ":" in x_forwarded_host and not x_forwarded_host.startswith("["):
            netloc = x_forwarded_host
        elif x_forwarded_port:
            netloc = f"{x_forwarded_host}:{x_forwarded_port}"
        else:
            netloc = x_forwarded_host
    else:
        netloc = parsed.netloc
        if x_forwarded_port and ":" not in netloc:
            netloc = f"{netloc}:{x_forwarded_port}"

    return urlunparse((scheme, _strip_default_port(scheme, netloc), parsed.path, "", "", ""))


def well_known_root_suffix() -> str:
    """The ``SERVER_ROOT_PATH`` segment inserted into a ``.well-known`` path (RFC 8414 / 9728
    path insertion), empty for a root-mounted proxy or an explicit ``/``.

    The discovery route registrations and the 401 challenges that advertise those routes both
    derive their path from this one function, so the ``resource_metadata`` URL a client is told
    to fetch cannot drift from the route that actually serves it.
    """
    root: Final = os.getenv("SERVER_ROOT_PATH", "")
    return "" if root == "/" else root


def get_route_relative_request_path(scope: Scope) -> str:
    """The request path the MCP route shapes are written against: the raw ASGI path with the
    deployment's ``root_path`` removed.

    ``scope["path"]`` and ``_original_path`` are both raw request-line paths, so on a sub-path
    deployment they still carry the ``SERVER_ROOT_PATH`` prefix (``/litellm/{server}/mcp``) while
    every route shape compared against them is root-relative. Mirrors the segment-boundary strip in
    :func:`litellm.proxy.auth.auth_utils.get_request_route`, which the rest of the MCP auth path
    already routes through, so ``/litellmfoo`` is not truncated under ``root_path=/litellm``."""
    raw_path = str(scope.get("_original_path") or scope.get("path", "") or "")
    root_path = str(scope.get("app_root_path") or scope.get("root_path") or "").rstrip("/")
    if root_path and (raw_path == root_path or raw_path.startswith(f"{root_path}/")):
        return raw_path[len(root_path) :]
    return raw_path


def get_passthrough_resource_metadata_url(scope: Scope, server_name: str) -> str:
    """The per-server protected-resource metadata URL matching the spelling the request
    arrived on, so a strict RFC 9728 client resolves the same route the proxy registered.
    ``_original_path`` preserves the ``/{server}/mcp`` spelling through the
    ``dynamic_mcp_route`` rewrite; the ``SERVER_ROOT_PATH`` segment is inserted exactly as
    the route decorators insert it (see :func:`well_known_root_suffix`)."""
    request: Final = Request(scope)
    base_url: Final = get_request_base_url(request)
    _path: Final = get_route_relative_request_path(scope)

    if _path.startswith(f"/{server_name}/mcp"):
        return f"{base_url}/.well-known/oauth-protected-resource{well_known_root_suffix()}/{server_name}/mcp"
    return f"{base_url}/.well-known/oauth-protected-resource{well_known_root_suffix()}/mcp/{server_name}"


def get_passthrough_www_authenticate(
    scope: Scope,
    server_name: str,
    invalid_token: bool = False,
) -> str:
    """The RFC 9728 ``WWW-Authenticate`` value advertising the per-server
    protected-resource metadata, with the RFC 6750 ``invalid_token`` error code when the
    caller presented a bearer that failed rather than no credential at all."""
    resource_metadata_url: Final = get_passthrough_resource_metadata_url(
        scope=scope,
        server_name=server_name,
    )
    error_attr: Final = 'error="invalid_token", ' if invalid_token else ""
    return f'Bearer {error_attr}resource_metadata="{resource_metadata_url}"'


def validate_loopback_redirect_uri(redirect_uri: str) -> None:
    """Require a loopback ``redirect_uri`` (OAuth 2.1 §4.1.2.1 + RFC 8252
    §7.3 native-app pattern). MCP clients are native apps that listen on
    a localhost port; rejecting non-loopback URIs prevents a malicious
    client from pointing the callback at its own server to capture the
    authorization code — the credential-theft primitive behind VERIA-57
    and pNr1PHa9.

    Accepts the literal ``localhost`` plus any IP in the loopback ranges
    (IPv4 ``127.0.0.0/8`` and IPv6 ``::1``). A string match on
    ``"127.0.0.1"`` alone would miss ``127.0.0.2`` and the full-form
    IPv6 loopback ``0:0:0:0:0:0:0:1``.
    """
    parsed: Final = _parse_redirect_uri_for_validation(redirect_uri)
    if parsed.scheme not in ("http", "https"):
        _oauth_invalid_request(
            f"redirect_uri scheme {parsed.scheme!r} is not allowed; use http or https.",
        )
    if parsed.fragment:
        _oauth_invalid_request(
            "redirect_uri must not contain a URL fragment (#...).",
        )
    host: Final = (parsed.hostname or "").lower()
    if host == "localhost":
        return
    try:
        if ip_address(host).is_loopback:
            return
    except ValueError:
        # Unparseable host (malformed IPv6, etc.) — treat as invalid,
        # don't let it bubble up as a 500.
        pass
    _oauth_invalid_request(
        "redirect_uri must use a loopback host (localhost or 127.0.0.0/8).",
        hint="Native MCP clients should register a callback on http://127.0.0.1:<port>/...",
    )


def _strip_default_port(scheme: str, netloc: str) -> str:
    """Return ``netloc`` lowercased with the scheme's default port
    stripped. ``Llm.Example.com:443`` with scheme ``https`` becomes
    ``llm.example.com``. Used so a literal netloc comparison between
    the proxy's origin and the client redirect_uri survives a load-
    balancer that sets ``X-Forwarded-Port: 443``.
    """
    if not netloc:
        return netloc
    lowered: Final = netloc.lower()
    if lowered.startswith("["):
        # IPv6 literal: port (if any) appears after the "]".
        close: Final = lowered.rfind("]")
        if close != -1 and lowered[close + 1 :].startswith(":"):
            try:
                port = int(lowered[close + 2 :])
            except ValueError:
                return lowered
            if _DEFAULT_PORTS.get(scheme) == port:
                return lowered[: close + 1]
        return lowered
    if ":" in lowered:
        host, _, port_str = lowered.rpartition(":")
        try:
            port = int(port_str)
        except ValueError:
            return lowered
        if _DEFAULT_PORTS.get(scheme) == port:
            return host
    return lowered


def _parse_trusted_redirect_origins() -> list[str]:
    """Parse ``MCP_TRUSTED_REDIRECT_ORIGINS`` into normalized entries.
    Empty / unset env var → empty list. Entries are lowercased and any
    scheme / path component the operator included is stripped. Default
    ``:443`` is also stripped from non-wildcard entries so
    ``app.example.com:443`` matches a redirect_netloc whose own ``:443``
    has already been normalized away — the allowlist path is https-only,
    so ``:443`` is the only default port that can legitimately appear.
    """
    raw: Final = os.environ.get(_TRUSTED_REDIRECT_ORIGINS_ENV, "").strip()
    if not raw:
        return []
    entries: Final[list[str]] = []
    for token in raw.split(","):
        entry = token.strip().lower()
        if not entry:
            continue
        if "://" in entry:
            entry = entry.split("://", 1)[1]
        entry = entry.split("/", 1)[0]
        if not entry:
            continue
        # Wildcards don't express port constraints; leave them alone.
        if not entry.startswith("*."):
            entry = _strip_default_port("https", entry)
        if entry:
            entries.append(entry)
    return entries


def _matches_trusted_origin_entry(netloc: str, entry: str) -> bool:
    """``entry`` is either ``host[:port]`` (exact match after port
    normalization) or ``*.suffix`` (subdomain wildcard; matches any
    strictly-deeper subdomain of ``suffix`` but not ``suffix`` itself).
    ``netloc`` is the already-port-normalized, lowercased netloc of
    the redirect_uri being validated.
    """
    if entry.startswith("*."):
        suffix: Final = entry[2:]
        if not suffix or suffix.startswith("."):
            return False
        # Strip port from netloc for wildcard host comparison;
        # wildcards don't express port constraints.
        host: Final = netloc.split(":", 1)[0] if ":" in netloc else netloc
        return host != suffix and host.endswith("." + suffix)
    return netloc == entry


def _normalize_native_redirect_uri(
    parsed: ParseResult,
) -> str:
    """Lowercase scheme, netloc, and path for allowlist comparison."""
    return urlunparse(
        (
            (parsed.scheme or "").lower(),
            (parsed.netloc or "").lower(),
            (parsed.path or "").lower(),
            "",
            "",
            "",
        )
    )


def _parse_trusted_native_redirect_uris() -> list[str]:
    """Built-in native MCP callbacks plus ``MCP_TRUSTED_NATIVE_REDIRECT_URIS``."""
    entries: Final[list[str]] = [uri.lower() for uri in _DEFAULT_NATIVE_REDIRECT_URIS]
    raw: Final = os.environ.get(_TRUSTED_NATIVE_REDIRECT_URIS_ENV, "").strip()
    if not raw:
        return entries
    for token in raw.split(","):
        entry = token.strip().lower()
        if entry and entry not in entries:
            entries.append(entry)
    return entries


def _native_wildcard_prefix_matches(normalized: str, prefix: str) -> bool:
    """Prefix match for ``entry*`` allowlist rows.

    When the prefix does not end with ``/``, only exact matches or
    deeper path segments (``prefix/...``) are accepted — not siblings
    like ``prefix-2``.
    """
    if not normalized.startswith(prefix):
        return False
    suffix: Final = normalized[len(prefix) :]
    if not suffix:
        return True
    if prefix.endswith("/"):
        return True
    return suffix[0] == "/"


def _matches_trusted_native_redirect_uri(parsed: ParseResult) -> bool:
    """Allowlisted private-use / custom-scheme OAuth callbacks for native MCP clients."""
    if parsed.fragment:
        return False
    # Query strings are not part of registered redirect_uris (RFC 6749 §3.1.2).
    # Rejecting them prevents allowlist bypass via ``.../callback?injected=...``.
    if parsed.query:
        return False
    if not parsed.netloc:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if "\\" in parsed.netloc:
        return False

    normalized: Final = _normalize_native_redirect_uri(parsed)
    for entry in _parse_trusted_native_redirect_uris():
        if entry.endswith("*"):
            if _native_wildcard_prefix_matches(normalized, entry[:-1]):
                return True
        elif normalized == entry:
            return True
    return False


def _parse_redirect_uri_for_validation(redirect_uri: str) -> ParseResult:
    try:
        return urlparse(redirect_uri)
    except ValueError:
        _oauth_invalid_request(
            "redirect_uri is not a valid URL.",
            hint="Use a full absolute URL for redirect_uri (e.g. https://your-host/ui/mcp/oauth/callback).",
        )


def is_loopback_redirect_host(parsed: ParseResult) -> bool:
    """True when the redirect host is loopback (RFC 8252 section 7.3).

    Shared by every redirect-URI policy in the MCP OAuth surface so that none of them
    hand-rolls its own host list: a literal ``("localhost", "127.0.0.1", "::1")`` tuple
    silently misses the rest of 127.0.0.0/8 and IPv6-mapped forms.
    """
    host: Final = (parsed.hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def validate_redirect_uri_shape(parsed: ParseResult) -> bool:
    """Validate redirect-URI *hygiene* and resolve allowlisted native callbacks.

    Returns True when ``parsed`` is an allowlisted native callback (the caller may accept
    it outright); returns False for http/https, leaving the trust decision to the caller;
    raises for a URI that no policy should ever accept (bad scheme, fragment, missing
    host, userinfo, backslash in the host).

    This is deliberately separate from :func:`validate_trusted_redirect_uri`, which adds
    the *first-party* trust policy (same-origin, loopback, ops allowlist) appropriate to
    the proxy's own OAuth endpoints. Public dynamic-client registration accepts any https
    client and relies on PKCE plus the consent screen instead, so it shares this hygiene
    rule but not that trust policy.
    """
    if parsed.scheme not in ("http", "https"):
        if _matches_trusted_native_redirect_uri(parsed):
            return True
        _oauth_invalid_request(
            f"redirect_uri scheme {parsed.scheme!r} is not allowed; use http/https "
            "or a registered native callback (e.g. cursor://).",
            hint="Add the full URI to MCP_TRUSTED_NATIVE_REDIRECT_URIS for custom native clients.",
        )
    if parsed.fragment:
        _oauth_invalid_request(
            "redirect_uri must not contain a URL fragment (#...).",
        )
    if not parsed.netloc:
        _oauth_invalid_request(
            "redirect_uri must include a host (e.g. https://your-host/path).",
        )
    if parsed.username is not None or parsed.password is not None:
        _oauth_invalid_request(
            "redirect_uri must not contain userinfo (user:pass@host).",
        )
    if "\\" in parsed.netloc:
        _oauth_invalid_request(
            "redirect_uri host must not contain backslashes.",
        )
    return False


def _resolve_proxy_base_for_redirect(request: Request) -> str | None:
    try:
        return get_request_base_url(request)
    except Exception as exc:
        verbose_logger.warning(
            "validate_trusted_redirect_uri: could not determine proxy origin, "
            "falling back to loopback + allowlist. error=%s",
            exc,
        )
        return None


def _trusted_redirect_uri_is_allowed(
    parsed: ParseResult,
    redirect_netloc: str,
    proxy_base: str | None,
) -> bool:
    if proxy_base:
        proxy_parsed: Final = urlparse(proxy_base)
        if parsed.scheme == proxy_parsed.scheme and redirect_netloc == _strip_default_port(
            proxy_parsed.scheme, proxy_parsed.netloc
        ):
            return True

    if is_loopback_redirect_host(parsed):
        return True

    if parsed.scheme == "https":
        for entry in _parse_trusted_redirect_origins():
            if _matches_trusted_origin_entry(redirect_netloc, entry):
                return True
    return False


def _build_trusted_redirect_rejection_message(
    redirect_uri: str,
    parsed: ParseResult,
    redirect_netloc: str,
    proxy_base: str | None,
) -> str:
    """Build a client-facing rejection message.

    Intentionally omits the proxy's resolved scheme / host / port to avoid
    leaking internal network topology (e.g. ``http://litellm-internal:4000``)
    through an unauthenticated endpoint. Full diagnostic detail — including
    the computed proxy base — is logged server-side by the caller.
    """
    redirect_origin: Final = _origin_label(parsed.scheme, redirect_netloc)
    proxy_parsed: Final = urlparse(proxy_base) if proxy_base else None
    proxy_netloc_norm: Final = (
        _strip_default_port(proxy_parsed.scheme, proxy_parsed.netloc) if proxy_parsed and proxy_parsed.netloc else ""
    )

    mismatch_parts: Final[list[str]] = []
    if proxy_parsed and proxy_parsed.netloc:
        if parsed.scheme != proxy_parsed.scheme:
            mismatch_parts.append(
                f"scheme: redirect_uri uses {parsed.scheme!r}, but the proxy "
                "resolved a different scheme "
                "(TLS often terminates at ingress — set PROXY_BASE_URL to https://… "
                "or trust X-Forwarded-Proto from your ingress)"
            )
        if redirect_netloc != proxy_netloc_norm:
            mismatch_parts.append(f"host/port: redirect_uri {redirect_netloc!r} does not match the proxy origin")

    if mismatch_parts:
        return f"redirect_uri origin ({redirect_origin}) does not match the proxy origin. " + "; ".join(mismatch_parts)
    return (
        f"redirect_uri ({redirect_uri!r}) is not allowed: not same-origin with "
        f"the proxy origin, not loopback, and not listed in "
        f"{_TRUSTED_REDIRECT_ORIGINS_ENV}."
    )


def _raise_trusted_redirect_uri_rejected(
    request: Request,
    redirect_uri: str,
    parsed: ParseResult,
    redirect_netloc: str,
    proxy_base: str | None,
) -> NoReturn:
    description: Final = _build_trusted_redirect_rejection_message(redirect_uri, parsed, redirect_netloc, proxy_base)

    hint: Final = (
        "Align the proxy public URL with the browser URL. Set PROXY_BASE_URL to your "
        "HTTPS origin (e.g. https://litellm.example.com), or enable "
        "general_settings.use_x_forwarded_for with mcp_trusted_proxy_ranges for your "
        "ingress. If the redirect_uri is a legitimate separate-origin OAuth client "
        "(e.g. a web app registering with the proxy from another host via dynamic client "
        f"registration), add its origin to {_TRUSTED_REDIRECT_ORIGINS_ENV}. "
        "Verify: curl https://<host>/.well-known/oauth-authorization-server "
        "| jq .issuer — issuer must match window.location.origin in the UI."
    )

    verbose_logger.warning(
        "MCP OAuth: rejecting redirect_uri %r. %s "
        "Computed proxy base=%r (PROXY_BASE_URL=%r). "
        "Inbound headers: X-Forwarded-Proto=%r X-Forwarded-Host=%r "
        "X-Forwarded-Port=%r Host=%r. "
        "Trusted-redirect-origins env=%r. "
        "Trusted-native-redirect-uris env=%r.",
        redirect_uri,
        description,
        proxy_base,
        os.environ.get("PROXY_BASE_URL"),
        request.headers.get("X-Forwarded-Proto"),
        request.headers.get("X-Forwarded-Host"),
        request.headers.get("X-Forwarded-Port"),
        request.headers.get("Host"),
        os.environ.get(_TRUSTED_REDIRECT_ORIGINS_ENV),
        os.environ.get(_TRUSTED_NATIVE_REDIRECT_URIS_ENV),
    )

    _oauth_invalid_request(
        description,
        hint=hint,
        redirect_uri=redirect_uri,
    )


def validate_trusted_redirect_uri(request: Request, redirect_uri: str) -> None:
    """Accept ``redirect_uri`` when it is (a) same-origin with the
    proxy's own request origin, (b) loopback, (c) listed in the
    ``MCP_TRUSTED_REDIRECT_ORIGINS`` ops allowlist, or (d) a built-in /
    env-configured native MCP client callback (e.g. ``cursor://``).

    Same-origin is VERIA-57's threat-model-safe equivalent of loopback:
    an attacker who can host content on the proxy's own HTTPS origin
    has already compromised the proxy, so the open-redirect + code-
    theft primitive that motivated the loopback-only rule does not
    apply. The same reasoning extends to ops-trusted first-party
    hosts (e.g. an internal web app registering as an OAuth client of
    the proxy on a sister domain).

    Allowlisted non-loopback hosts are accepted only when the
    redirect_uri scheme is ``https`` — an attacker on the network
    cannot elevate to https without controlling the host's TLS key.

    Use this in the discoverable OAuth proxy endpoints that serve both
    native clients and the proxy's UI / cross-origin web clients. The
    BYOK endpoints, which only serve native MCP clients, retain
    :func:`validate_loopback_redirect_uri`.
    """
    parsed: Final = _parse_redirect_uri_for_validation(redirect_uri)
    if validate_redirect_uri_shape(parsed):
        return
    redirect_netloc: Final = _strip_default_port(parsed.scheme, parsed.netloc)
    proxy_base: Final = _resolve_proxy_base_for_redirect(request)
    if _trusted_redirect_uri_is_allowed(parsed, redirect_netloc, proxy_base):
        return
    _raise_trusted_redirect_uri_rejected(request, redirect_uri, parsed, redirect_netloc, proxy_base)


def canonicalize_url_identity(url: str) -> str:
    """Normalize a URL to a comparable identity: lowercase scheme and host, drop the scheme's default
    port, and strip userinfo, params, query, fragment and a trailing slash while keeping IPv6
    brackets. The one URL-canonicalization primitive shared by the RFC 8707 resource emitter and the
    RFC 8414 issuer/authorize-endpoint comparison, so the default-port and IPv6 rules cannot be
    present in one and missing in the other. The netloc (not ``parsed.hostname``) carries the
    authority so ``[::1]:8080`` survives with its brackets intact."""
    parsed: Final = urlparse(url)
    scheme: Final = parsed.scheme.lower()
    netloc: Final = _strip_default_port(scheme, parsed.netloc.rpartition("@")[2])
    return urlunparse((scheme, netloc, parsed.path.rstrip("/"), "", "", ""))


def oauth_client_registration_matches(
    registered_issuer: str | None,
    registered_url: str | None,
    current_issuer: str | None,
    current_url: str | None,
) -> bool:
    if registered_issuer and current_issuer:
        return registered_issuer == current_issuer
    return not registered_url or registered_url == current_url


def canonical_resource_uri(url: str) -> str | None:
    """Canonicalize an upstream MCP server URL into an RFC 8707 resource identifier.

    Keeps only the scheme, host, port and path, which is the shape the MCP authorization spec's
    "Canonical Server URI" section describes and every one of its examples takes; the reference
    implementation is ``mcp.shared.auth_utils.resource_url_from_server_url``, and this is the stricter
    variant. The scheme and host are lowercased, the scheme's default port is dropped so
    ``https://host:443/mcp`` and ``https://host/mcp`` never present as two resources, and a trailing
    slash is dropped so ``https://host/mcp/`` and ``https://host/mcp`` do not either.

    Userinfo, query and fragment are dropped rather than carried. A transport URL routinely holds
    credentials in exactly those components (``user:password@``, ``?api_key=``), while a resource
    indicator names the resource and nothing else; this value is published somewhere the transport
    URL never goes, into the authorization redirect the browser follows and into token request
    bodies, so carrying them would disclose them to the authorization server, its logs, and browser
    history. RFC 8707 forbids a fragment outright and says a resource SHOULD NOT carry a query. An
    upstream whose identifier genuinely needs more than this is served by setting
    ``upstream_resource`` explicitly, which is passed through untouched.

    Returns ``None`` when the URL is not absolute, which cannot yield a valid resource identifier.
    """
    parsed: Final = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        return None
    return canonicalize_url_identity(url)


def resolve_upstream_resource(mcp_server: "MCPServer") -> str | None:
    """Resolve the RFC 8707 ``resource`` value this server's upstream OAuth legs must carry.

    The MCP authorization spec requires an MCP client to send ``resource`` on both the
    authorization request and every token request, naming the canonical URI of the MCP server the
    token is for. Authorization server temperaments are irreconcilable and undetectable, so this
    stays an explicit per-server opt-in: most SaaS providers ignore the parameter, some hard-reject
    it and express audience through scopes instead, and strict or MCP-native ones refuse to mint a
    correctly scoped token without it (``invalid_target``).

    ``None`` or blank omits the parameter, which is the default and preserves the behavior of every
    server working today. ``"auto"`` derives the canonical URI from the server's own URL; it is not
    an absolute URI, so RFC 8707 guarantees it can never collide with a real resource value. Any
    other value is sent verbatim, because the identifier has to match what the authorization server
    expects exactly and normalizing it could break that match.

    Every upstream leg for a server resolves through this one function, so the authorize request
    and the token requests cannot disagree; a token request naming a resource the authorization
    request never asked for is itself an ``invalid_target`` under RFC 8707.
    """
    configured: Final = (mcp_server.upstream_resource or "").strip()
    if not configured:
        return None
    if configured.lower() != UPSTREAM_RESOURCE_AUTO:
        return configured
    if not mcp_server.url:
        verbose_logger.warning(
            "MCP server %s sets upstream_resource=auto but has no url to derive a resource "
            "identifier from; omitting the RFC 8707 resource parameter. Set upstream_resource to "
            "the exact resource identifier the authorization server expects instead.",
            mcp_server.server_id,
        )
        return None
    canonical: Final = canonical_resource_uri(mcp_server.url)
    if canonical is None:
        verbose_logger.warning(
            "MCP server %s sets upstream_resource=auto but its url is not an absolute URI, so no "
            "RFC 8707 resource identifier could be derived; omitting the resource parameter",
            mcp_server.server_id,
        )
    return canonical


def build_upstream_oauth2_token_request(
    mcp_server: "MCPServer",
    *,
    auth_method: object,
    client_id: str | None,
    client_secret: str | None,
    cimd_client_id: str | None = None,
) -> TokenEndpointClientAuth:
    """Client auth plus the RFC 8707 ``resource`` for one upstream plain-OAuth2 token request.

    Resolving both in one call is what stops a leg authenticating without naming the resource its
    sibling legs named; the RFC 8693 legs (OBO, id_jag) carry ``audience`` and stay on
    ``build_token_endpoint_client_auth``. The client-auth inputs are passed in because a leg may
    authenticate as the caller's own client rather than the server's; ``resource`` always comes from
    the server, so no leg can choose or forget it.
    """
    selected_cimd_id: Final = cimd_client_id or get_cimd_client_id(mcp_server)
    client_auth: Final = build_token_endpoint_client_auth(
        auth_method=None if selected_cimd_id else normalize_token_endpoint_auth_method(auth_method),
        client_id=selected_cimd_id or client_id,
        client_secret=None if selected_cimd_id else client_secret,
    )
    resource: Final = resolve_upstream_resource(mcp_server)
    if not resource:
        return client_auth
    return TokenEndpointClientAuth(headers=client_auth.headers, body={**client_auth.body, "resource": resource})


UPSTREAM_SCOPE_PREFIX: Final = "litellm:mcp_scope:"


@dataclass(frozen=True, slots=True)
class UpstreamScope:
    server_id: str
    permission: str


def encode_upstream_scope(server_id: str, permission: str) -> str:
    return f"{UPSTREAM_SCOPE_PREFIX}{server_id.encode().hex()}:{permission.encode().hex()}"


def decode_upstream_scope(token: str) -> UpstreamScope | None:
    encoded: Final = token.removeprefix(UPSTREAM_SCOPE_PREFIX).split(":")
    if not token.startswith(UPSTREAM_SCOPE_PREFIX) or len(encoded) != 2:
        return None
    try:
        server_id: Final = bytes.fromhex(encoded[0]).decode()
        permission: Final = bytes.fromhex(encoded[1]).decode()
    except (ValueError, UnicodeError):
        return None
    if not server_id or re.fullmatch(r"[!#-\[\]-~]+", permission) is None:
        return None
    if encode_upstream_scope(server_id, permission) != token:
        return None
    return UpstreamScope(server_id, permission)
