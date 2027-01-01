import asyncio
import concurrent.futures
import functools
import inspect
import math
import os
import re
import socket
import ssl
import sys
import threading
import time
import weakref
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from http.cookiejar import CookieJar, DefaultCookiePolicy
from io import BytesIO
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, NoReturn, Optional, TypeAlias, TypedDict, TypeVar

import anyio
import certifi
import httpx
from aiohttp import ClientSession, DummyCookieJar, TCPConnector
from httpx import USE_CLIENT_DEFAULT, AsyncHTTPTransport, HTTPTransport
from httpx._client import BaseClient, UseClientDefault
from httpx._config import DEFAULT_LIMITS
from httpx._types import CertTypes, HeaderTypes, QueryParamTypes, RequestFiles
from httpx._utils import get_environment_proxies
from pydantic import TypeAdapter

import litellm
from litellm._logging import redact_aws_sigv4_echoes, redact_aws_sigv4_echoes_in_body, verbose_logger
from litellm.constants import (
    _DEFAULT_TTL_FOR_HTTPX_CLIENTS,
    AIOHTTP_CONNECTOR_LIMIT,
    AIOHTTP_CONNECTOR_LIMIT_PER_HOST,
    AIOHTTP_KEEPALIVE_TIMEOUT,
    AIOHTTP_NEEDS_CLEANUP_CLOSED,
    AIOHTTP_SO_KEEPALIVE,
    AIOHTTP_TCP_KEEPCNT,
    AIOHTTP_TCP_KEEPIDLE,
    AIOHTTP_TCP_KEEPINTVL,
    AIOHTTP_TTL_DNS_CACHE,
    COMPLETION_HTTP_FALLBACK_SECONDS,
    DEFAULT_SSL_CIPHERS,
    HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS,
)
from litellm.litellm_core_utils.logging_utils import track_llm_api_timing
from litellm.litellm_core_utils.request_timeout_resolver import (
    get_configured_request_timeout,
)
from litellm.llms.base_llm.auth.token_exchange import JwtBearerTokenExchangeEngine, default_token_exchange_engine
from litellm.llms.base_llm.auth.types import MintedToken
from litellm.llms.custom_httpx.accept_encoding import ACCEPT_ENCODING_HEADER
from litellm.llms.custom_httpx.aiohttp_pool_diagnostics import build_pool_wait_trace_config
from litellm.llms.custom_httpx.aws_signature_rejection import (
    adropping_signature_rejected_connections,
    dropping_signature_rejected_connections,
)
from litellm.llms.custom_httpx.first_output_deadline import first_output_deadline_hooks
from litellm.llms.custom_httpx.http2_connection_spread import AsyncHTTP2ConnectionSpread
from litellm.llms.custom_httpx.http2_graceful_goaway import drain_http2_connections_on_graceful_goaway
from litellm.types.llms.custom_http import *

if TYPE_CHECKING:
    from botocore.awsrequest import HTTPHeaders

    from litellm import LlmProviders
    from litellm.litellm_core_utils.litellm_logging import (
        Logging as LiteLLMLoggingObject,
    )
    from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
else:
    LlmProviders = Any
    LiteLLMLoggingObject = Any
    LiteLLMAiohttpTransport = Any

try:
    from litellm._version import version
except Exception:
    version = "0.0.0"


# aiohttp 3.10+ exposes a `socket_factory` kwarg on TCPConnector. Older
# versions don't — detect once and skip the keep-alive wiring there.
# https://docs.aiohttp.org/en/stable/client_reference.html#aiohttp.TCPConnector
_AIOHTTP_SUPPORTS_SOCKET_FACTORY: Final = "socket_factory" in inspect.signature(TCPConnector.__init__).parameters

_AddrInfo: TypeAlias = tuple[int | socket.AddressFamily, int | socket.SocketKind, int, str, tuple[object, ...]]

_RequestContent: TypeAlias = str | bytes | Iterable[bytes] | AsyncIterable[bytes]
_OptionalRequestHeaders: TypeAlias = "Mapping[str, object] | HTTPHeaders | None"
_RequestParams: TypeAlias = Mapping[str, object] | QueryParamTypes


def _query_params_of(params: _RequestParams | None) -> httpx.QueryParams:
    return httpx.QueryParams(params)  # pyright: ignore[reportArgumentType]  # httpx handles a non-primitive value itself


def _build_request(
    client: httpx.Client | httpx.AsyncClient,
    method: str,
    url: str,
    *,
    params: _RequestParams | None,
    headers: _OptionalRequestHeaders,
    data: Mapping[str, object] | None = None,
    json: object = None,
    files: RequestFiles | None = None,
    content: _RequestContent | None = None,
    timeout: float | httpx.Timeout | UseClientDefault | None = USE_CLIENT_DEFAULT,
) -> httpx.Request:
    return client.build_request(
        method,
        url,
        params=params,  # pyright: ignore[reportArgumentType]  # httpx handles a non-primitive value itself
        headers=headers,  # pyright: ignore[reportArgumentType]  # httpx raises its own TypeError on a non-str value
        data=data,
        json=json,
        files=files,
        content=content,
        timeout=timeout,
    )


_IPV4_LOCAL_ADDRESS: Final = "0.0.0.0"

_HttpxTransportT = TypeVar("_HttpxTransportT", httpx.BaseTransport, httpx.AsyncBaseTransport)
_MaskableT = TypeVar("_MaskableT")

HTTPEventHooks: TypeAlias = Mapping[str, list[Callable[..., object]]]


def http2_enabled() -> bool:
    from litellm.secret_managers.main import str_to_bool

    return litellm.http2 is True or str_to_bool(os.getenv("LITELLM_HTTP2", "False")) is True


_HTTP2_OFF_VALUES: Final = frozenset({"false", "0", "no", "off"})


def _is_http2_off(value: bool | int | str | None) -> bool:
    return str(value).strip().lower() in _HTTP2_OFF_VALUES


def http2_disabled() -> bool:
    return _is_http2_off(litellm.http2) or _is_http2_off(os.getenv("LITELLM_HTTP2"))


def _resolve_http2(provider_default: bool, ssl_verify: VerifyTypes | None) -> bool:
    if http2_enabled():
        return True
    return provider_default and not http2_disabled() and not isinstance(ssl_verify, ssl.SSLContext)


def _aiohttp_env_proxies_disabled() -> bool:
    from litellm.secret_managers.main import str_to_bool

    return litellm.disable_aiohttp_trust_env or str_to_bool(os.getenv("DISABLE_AIOHTTP_TRUST_ENV", "False")) is True


_AIOHTTP_EQUIVALENT_LIMITS: Final = httpx.Limits(
    max_connections=AIOHTTP_CONNECTOR_LIMIT if AIOHTTP_CONNECTOR_LIMIT > 0 else None,
    max_keepalive_connections=None,
    keepalive_expiry=AIOHTTP_KEEPALIVE_TIMEOUT,
)


def normalize_keepalive_timeout(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed: Final[float] = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        return None
    return parsed


def _shared_session_keepalive_timeout(shared_session: Optional["ClientSession"]) -> float | None:
    if shared_session is None:
        return None
    connector: Final = getattr(shared_session, "connector", None)
    return normalize_keepalive_timeout(getattr(connector, "_keepalive_timeout", None))


def resolve_keepalive_timeout(
    keepalive_timeout: float | None = None,
    shared_session: Optional["ClientSession"] = None,
) -> float:
    _ = shared_session
    normalized: Final = normalize_keepalive_timeout(keepalive_timeout)
    if normalized is not None:
        return normalized
    return float(AIOHTTP_KEEPALIVE_TIMEOUT)


def _select_matching_shared_session(
    shared_session: Optional["ClientSession"],
    expected_keepalive_timeout: float,
) -> Optional["ClientSession"]:
    if shared_session is None:
        return None
    session_timeout: Final = _shared_session_keepalive_timeout(shared_session)
    if not shared_session.closed and (session_timeout is None or session_timeout == expected_keepalive_timeout):
        return shared_session

    if "litellm.proxy.proxy_server" not in sys.modules:
        return None
    from litellm.proxy import proxy_server

    candidate: Final = proxy_server.shared_aiohttp_sessions.get(expected_keepalive_timeout)
    if candidate is not None and not candidate.closed:
        return candidate
    if expected_keepalive_timeout == float(AIOHTTP_KEEPALIVE_TIMEOUT):
        default_session: Final = proxy_server.shared_aiohttp_session
        if default_session is not None and not default_session.closed:
            return default_session
    return None


def build_httpx_limits(
    replaces_aiohttp: bool,
    keepalive_timeout: float | None = None,
) -> httpx.Limits:
    base_limits: Final = _AIOHTTP_EQUIVALENT_LIMITS if replaces_aiohttp else DEFAULT_LIMITS
    normalized: Final = normalize_keepalive_timeout(keepalive_timeout)
    if normalized is None:
        return base_limits
    return httpx.Limits(
        max_connections=base_limits.max_connections,
        max_keepalive_connections=base_limits.max_keepalive_connections,
        keepalive_expiry=normalized,
    )


def _environment_proxy_mounts(
    build_proxy_transport: Callable[[str], _HttpxTransportT],
) -> Mapping[str, _HttpxTransportT | None]:
    """httpx skips its own HTTP(S)_PROXY / NO_PROXY mounts whenever an explicit `transport=` is passed."""
    return MappingProxyType(
        {
            pattern: None if proxy_url is None else build_proxy_transport(proxy_url)
            for pattern, proxy_url in get_environment_proxies().items()
        }
    )


class _TCPConnectorKwargs(TypedDict, total=False):
    local_addr: tuple[str, int] | None
    ssl: "ssl.SSLContext | bool"
    keepalive_timeout: float
    ttl_dns_cache: int
    enable_cleanup_closed: bool
    limit: int
    limit_per_host: int
    socket_factory: Callable[[_AddrInfo], socket.socket]


def build_aiohttp_keepalive_socket_factory() -> Callable[[_AddrInfo], socket.socket] | None:
    """
    Build a socket_factory that enables SO_KEEPALIVE on aiohttp TCP sockets.

    Why: by default, aiohttp creates sockets without SO_KEEPALIVE, so the kernel
    sends nothing during a long idle TCP connection. NAT/LB hops (e.g. AWS NAT
    Gateway, 350s idle timeout) reap the flow well before slow provider
    responses (OpenAI/Azure: up to 600s) arrive. Enabling SO_KEEPALIVE makes
    the kernel emit TCP probes that reset the NAT idle timer.

    Returns None when AIOHTTP_SO_KEEPALIVE is disabled or aiohttp is too old.
    """
    if not AIOHTTP_SO_KEEPALIVE or not _AIOHTTP_SUPPORTS_SOCKET_FACTORY:
        return None

    def factory(addr_info: _AddrInfo) -> socket.socket:
        family, type_, proto = addr_info[0], addr_info[1], addr_info[2]
        sock: Final = socket.socket(family=family, type=type_, proto=proto)
        sock.setblocking(False)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        # Linux: TCP_KEEPIDLE is idle-before-first-probe.
        # macOS/Darwin: TCP_KEEPALIVE is the equivalent.
        if hasattr(socket, "TCP_KEEPIDLE"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, AIOHTTP_TCP_KEEPIDLE)
        elif hasattr(socket, "TCP_KEEPALIVE"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, AIOHTTP_TCP_KEEPIDLE)
        if hasattr(socket, "TCP_KEEPINTVL"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, AIOHTTP_TCP_KEEPINTVL)
        if hasattr(socket, "TCP_KEEPCNT"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, AIOHTTP_TCP_KEEPCNT)
        return sock

    return factory


_build_aiohttp_keepalive_socket_factory = build_aiohttp_keepalive_socket_factory


def get_default_headers() -> dict[str, str]:
    """
    Get default headers for HTTP requests.

    - Default: `User-Agent: litellm/{version}`
    - Override: set `LITELLM_USER_AGENT` to fully override the header value.
    - `Accept-Encoding` offers everything httpx decodes but zstd (see accept_encoding.py).
    """
    user_agent: Final = os.environ.get("LITELLM_USER_AGENT")
    return {**ACCEPT_ENCODING_HEADER, "User-Agent": user_agent if user_agent is not None else default_user_agent()}


def default_user_agent() -> str:
    return f"litellm/{version}"


# Initialize headers (User-Agent)
headers: Final = get_default_headers()

# https://www.python-httpx.org/advanced/timeouts
_DEFAULT_TIMEOUT: Final = httpx.Timeout(
    timeout=COMPLETION_HTTP_FALLBACK_SECONDS,
    connect=HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS,
)


def default_cached_client_timeout() -> httpx.Timeout:
    """Timeout for cached default httpx clients; honors an explicit litellm.request_timeout."""
    configured: Final = get_configured_request_timeout()
    if configured is None:
        return _DEFAULT_TIMEOUT
    return httpx.Timeout(timeout=configured, connect=HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS)


_CLIENT_REFCOUNT_WHEN_HANDLER_IS_SOLE_REFERRER: Final = 2


def _handler_may_close_client(client_refcount: int, owns_client: bool) -> bool:
    """
    Whether a handler being finalized may close its client.

    Only when the handler built the client and is still its sole referrer. Finalization
    proves that nothing references the *handler*; it proves nothing about the client, which
    a cached handler may have handed to consumers that outlive it. Callers must read the
    refcount at the call site, since binding the client to a parameter would inflate it.
    """
    return owns_client and client_refcount <= _CLIENT_REFCOUNT_WHEN_HANDLER_IS_SOLE_REFERRER


def _drop_streaming_anchor(_handler: object) -> None:
    """Release a handler anchored to a streaming response. See ``anchor_handler_to``.

    The work is the reference held until this point, so there is nothing to do here.
    """


def anchor_handler_to(response: httpx.Response, handler: object) -> None:
    """Keep the handler alive for as long as a streaming response can still read.

    A body still arriving reads through the handler's connection pool, and closing
    the client tears that pool down. The refcount ``_handler_may_close_client``
    reads cannot see that body: the reference graph runs response -> stream ->
    connection and stops there, so a client carrying one looks exactly like an
    unreferenced client, and the finalizer closes it mid-body.

    ``weakref.finalize`` holds the handler in its own registry rather than on the
    response, which matters twice. The handler stays out of the response's
    reference cycle, so it is finalized by refcount once the anchor drops and can
    still schedule an async close, instead of being finalized inside a cyclic
    collection that reaps its aiohttp session in the same pass. And a handler
    serving several streams collects only once every one of them is done, because
    each anchor holds it separately.
    """
    weakref.finalize(response, _drop_streaming_anchor, handler)


class _RetryClientStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, client: httpx.AsyncClient) -> None:
        self._stream = stream
        self._client = client
        self._cleanup: asyncio.Task[None] | None = None

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._stream:
                yield chunk
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        started_cleanup: Final = self._cleanup is None
        if self._cleanup is None:
            self._cleanup = _start_retry_client_cleanup(self._client, self._stream)
        await _wait_for_retry_client_cleanup(self._cleanup, report_error=started_cleanup)


def _start_retry_client_cleanup(
    client: httpx.AsyncClient, stream: httpx.AsyncByteStream | None = None
) -> asyncio.Task[None]:
    async def close() -> None:
        try:
            if stream is not None:
                await stream.aclose()
        finally:
            await client.aclose()

    return asyncio.create_task(close())


async def _wait_for_retry_client_cleanup(cleanup: asyncio.Task[None], *, report_error: bool = True) -> None:
    try:
        await asyncio.wait((cleanup,))
    except asyncio.CancelledError:
        with anyio.CancelScope(shield=True):
            while not cleanup.done():
                try:
                    await asyncio.wait((cleanup,))
                except asyncio.CancelledError:
                    continue
        if not cleanup.cancelled():
            cleanup.exception()
        raise
    if report_error:
        cleanup.result()


async def _close_retry_client(client: httpx.AsyncClient) -> None:
    await _wait_for_retry_client_cleanup(_start_retry_client_cleanup(client))


async def _hand_retry_client_to(response: httpx.Response, client: httpx.AsyncClient) -> httpx.Response:
    if response.is_closed:
        await _close_retry_client(client)
    else:
        stream: Final = response.stream
        if not isinstance(stream, httpx.AsyncByteStream):
            await _close_retry_client(client)
            raise TypeError("An async retry must return an async stream")
        response.stream = _RetryClientStream(stream, client)  # rebind-ok: preserve HTTPX response identity
    return response


def blocked_cookie_jar() -> CookieJar:
    """A jar that stores no response cookie and sends none, for httpx clients.

    LiteLLM's outbound clients are pooled and shared by every caller, so a cookie one
    upstream sets would be replayed to every other upstream on a matching domain.
    """
    return CookieJar(policy=DefaultCookiePolicy(allowed_domains=()))


_STREAMING_ERROR_BODY_READ_TIMEOUT_SECONDS: Final = 5.0
_STREAMING_ERROR_BODY_READ_EXECUTOR: Final = concurrent.futures.ThreadPoolExecutor(
    max_workers=50,
    thread_name_prefix="litellm-streaming-error-body-read",
)


_SURROGATE_RE: Final = re.compile(r"[\ud800-\udfff]")


def _repair_surrogates(value: str) -> str:
    if not _SURROGATE_RE.search(value):
        return value
    return value.encode("utf-16-le", errors="surrogatepass").decode("utf-16-le", errors="replace")


def _prepare_request_data_and_content(
    data: Mapping[str, object] | str | bytes | None = None,
    content: _RequestContent | None = None,
) -> tuple[Mapping[str, object] | None, _RequestContent | None]:
    """
    Helper function to route data/content parameters correctly for httpx requests

    This prevents httpx DeprecationWarnings that cause memory leaks.

    Background:
    - httpx shows a DeprecationWarning when you pass bytes/str to `data=`
    - It wants you to use `content=` instead for bytes/str
    - The warning itself leaks memory when triggered repeatedly

    Solution:
    - Move bytes/str from `data=` to `content=` before calling build_request
    - Keep dicts in `data=` (that's still the correct parameter for dicts)

    Args:
        data: Request data (can be dict, str, or bytes)
        content: Request content (raw bytes/str)

    Returns:
        Tuple of (request_data, request_content) properly routed for httpx
    """
    request_data = None
    request_content = content

    if data is not None:
        if isinstance(data, (bytes, str)):
            # Bytes/strings belong in content= (only if not already provided)
            if content is None:
                request_content = data
        else:
            # dict/Mapping stays in data= parameter
            request_data = data

    return request_data, _repair_surrogates(request_content) if isinstance(request_content, str) else request_content


# Cache for SSL contexts to avoid creating duplicate contexts with the same configuration
_ssl_context_cache: Final[dict[tuple[str | None, str | None, str | None, bool], ssl.SSLContext]] = {}
_rsa_key_exchange_and_chacha20_excluded: Final = threading.Event()


def _set_ciphers(
    context: ssl.SSLContext, ssl_security_level: str | None, rsa_key_exchange_and_chacha20_excluded: bool
) -> None:
    """
    Offer TLS 1.2 and up with SSL_SECURITY_LEVEL's cipher string if set, else DEFAULT_SSL_CIPHERS.
    With RSA key exchange and ChaCha20 excluded, drop their TLS 1.2 suites, or offer only TLS 1.3 and log a warning
    when the string has no other TLS 1.2 suite. TLS 1.3 suites come from OpenSSL's config, which set_ciphers can't
    change.
    """
    ciphers: Final = (
        ssl_security_level if ssl_security_level and isinstance(ssl_security_level, str) else DEFAULT_SSL_CIPHERS
    )
    context.minimum_version = ssl.TLSVersion.TLSv1_2  # rebind-ok: sets up the caller's context in place
    context.set_ciphers(ciphers)
    if rsa_key_exchange_and_chacha20_excluded:
        try:
            context.set_ciphers(f"{ciphers}:!kRSA:!CHACHA20")
        except ssl.SSLError:
            context.minimum_version = ssl.TLSVersion.TLSv1_3  # rebind-ok: sets up the caller's context in place
            verbose_logger.warning(
                "fips_mode: cipher list '%s' has no TLS 1.2 suite without RSA key exchange or ChaCha20, "
                "so outbound TLS offers only TLS 1.3 and TLS 1.2-only servers will fail.",
                ciphers,
            )


def rsa_key_exchange_and_chacha20_excluded() -> bool:
    return _rsa_key_exchange_and_chacha20_excluded.is_set()


def exclude_rsa_key_exchange_and_chacha20(excluded: bool) -> None:
    """
    Turn RSA key exchange and TLS 1.2 ChaCha20 off or back on for new SSL contexts and every cached one, which clients
    already hold.
    """
    if excluded == _rsa_key_exchange_and_chacha20_excluded.is_set():
        return
    if excluded:
        _rsa_key_exchange_and_chacha20_excluded.set()
    else:
        _rsa_key_exchange_and_chacha20_excluded.clear()
    for (_, ssl_security_level, _, _), context in list(_ssl_context_cache.items()):
        _set_ciphers(context, ssl_security_level, excluded)


def _create_ssl_context(
    cafile: str | None,
    ssl_security_level: str | None,
    ssl_ecdh_curve: str | None,
) -> ssl.SSLContext:
    """
    Create an SSL context with the given configuration.
    This is separated from get_ssl_configuration to enable caching.
    """
    custom_ssl_context: Final = ssl.create_default_context(cafile=cafile)

    _set_ciphers(custom_ssl_context, ssl_security_level, _rsa_key_exchange_and_chacha20_excluded.is_set())

    # Configure ECDH curve for key exchange (e.g., to disable PQC and improve performance)
    # Set SSL_ECDH_CURVE env var or litellm.ssl_ecdh_curve to 'X25519' to disable PQC
    # Common valid curves: X25519, prime256v1, secp384r1, secp521r1
    if ssl_ecdh_curve and isinstance(ssl_ecdh_curve, str):
        try:
            custom_ssl_context.set_ecdh_curve(ssl_ecdh_curve)
            verbose_logger.debug("SSL ECDH curve set to: %s", ssl_ecdh_curve)
        except AttributeError:
            verbose_logger.warning(
                "SSL ECDH curve configuration not supported. Python version: %s, OpenSSL version: %s. Requested curve: %s. Continuing with default curves.",
                sys.version.split()[0],
                ssl.OPENSSL_VERSION,
                ssl_ecdh_curve,
            )
        except ValueError as e:
            # Invalid curve name
            verbose_logger.warning(
                "Invalid SSL ECDH curve name: '%s'. %s. Common valid curves: X25519, prime256v1, secp384r1, secp521r1. Continuing with default curves (including PQC).",
                ssl_ecdh_curve,
                e,
            )

    return custom_ssl_context


def get_ssl_verify(
    ssl_verify: bool | str | None = None,
) -> bool | str:
    """
    Common utility to resolve the SSL verification setting.
    Prioritizes:
    1. Passed-in ssl_verify
    2. os.environ["SSL_VERIFY"]
    3. litellm.ssl_verify
    4. os.environ["SSL_CERT_FILE"] (if ssl_verify is True)

    Returns:
        Union[bool, str]: The resolved SSL verification setting (bool or path to CA bundle)
    """
    from litellm.secret_managers.main import str_to_bool

    if ssl_verify is None:
        ssl_verify = os.getenv("SSL_VERIFY", litellm.ssl_verify)

    # Convert string "False"/"True" to boolean if applicable
    if isinstance(ssl_verify, str):
        # If it's a file path, return it directly
        if os.path.exists(ssl_verify):
            return ssl_verify

        # Otherwise, check if it's a boolean string
        ssl_verify_bool: Final = str_to_bool(ssl_verify)
        if ssl_verify_bool is not None:
            ssl_verify = ssl_verify_bool

    # If SSL verification is enabled, check for SSL_CERT_FILE override
    if ssl_verify is True:
        ssl_cert_file: Final = os.getenv("SSL_CERT_FILE")
        if ssl_cert_file and os.path.exists(ssl_cert_file):
            return ssl_cert_file

    return ssl_verify if ssl_verify is not None else True


def get_ssl_configuration(
    ssl_verify: VerifyTypes | None = None,
    http2: bool = False,
    *,
    cached: bool = True,
) -> bool | str | ssl.SSLContext:
    """
    Unified SSL configuration function that handles ssl_context and ssl_verify logic.

    SSL Configuration Priority:
    1. If ssl_verify is provided -> is a SSL context use the custom SSL context
    2. If ssl_verify is False -> disable SSL verification (ssl=False)
    3. If ssl_verify is a string -> use it as a path to CA bundle file
    4. If SSL_CERT_FILE environment variable is set and exists -> use it as CA bundle file
    5. Else will use default SSL context with certifi CA bundle

    If ssl_security_level is set, it will apply the security level to the SSL context.

    SSL contexts are cached to avoid creating duplicate contexts with the same configuration,
    which reduces memory allocation and improves performance.

    Args:
        ssl_verify: SSL verification setting. Can be:
            - None: Use default from environment/litellm settings
            - False: Disable SSL verification
            - True: Enable SSL verification
            - str: Path to CA bundle file
        http2: Whether the context is for an HTTP/2 client. httpx sets ALPN on the context it is given,
            so HTTP/2 clients get their own cached context instead of sharing the HTTP/1.1 one
        cached: False returns a new SSLContext the caller may modify without affecting other clients.

    Returns:
        Union[bool, str, ssl.SSLContext]: Appropriate SSL configuration
    """
    if isinstance(ssl_verify, ssl.SSLContext):
        # If ssl_verify is already an SSLContext, return it directly
        return ssl_verify

    # Get resolved ssl_verify
    ssl_verify = get_ssl_verify(ssl_verify=ssl_verify)

    ssl_security_level: Final = os.getenv("SSL_SECURITY_LEVEL", litellm.ssl_security_level)
    ssl_ecdh_curve: Final = os.getenv("SSL_ECDH_CURVE", litellm.ssl_ecdh_curve)

    cafile = None
    if isinstance(ssl_verify, str) and os.path.exists(ssl_verify):
        cafile = ssl_verify
    if not cafile:
        ssl_cert_file: Final = os.getenv("SSL_CERT_FILE")
        if ssl_cert_file and os.path.exists(ssl_cert_file):
            cafile = ssl_cert_file
        else:
            cafile = certifi.where()

    if ssl_verify is not False and not cached:
        return _create_ssl_context(
            cafile=cafile,
            ssl_security_level=ssl_security_level,
            ssl_ecdh_curve=ssl_ecdh_curve,
        )

    if ssl_verify is not False:
        # Create cache key from configuration parameters
        cache_key: Final = (cafile, ssl_security_level, ssl_ecdh_curve, http2)

        # Check if we have a cached SSL context for this configuration
        if cache_key not in _ssl_context_cache:
            _ssl_context_cache[cache_key] = _create_ssl_context(
                cafile=cafile,
                ssl_security_level=ssl_security_level,
                ssl_ecdh_curve=ssl_ecdh_curve,
            )

        # Return the cached SSL context
        return _ssl_context_cache[cache_key]

    return ssl_verify


def _httpx_default_verify_unless_configured(verify: VerifyTypes) -> VerifyTypes:
    litellm_defaults: Final = (get_ssl_configuration(True), get_ssl_configuration(True, http2=True))
    return True if any(verify is default for default in litellm_defaults) else verify


_shared_realtime_ssl_context: bool | str | ssl.SSLContext | None = None


def get_shared_realtime_ssl_context() -> bool | str | ssl.SSLContext:
    """
    Lazily create the SSL context reused by realtime websocket clients so we avoid
    import-order cycles during startup while keeping a single shared configuration.
    """
    global _shared_realtime_ssl_context
    if _shared_realtime_ssl_context is None:
        _shared_realtime_ssl_context = get_ssl_configuration()
    return _shared_realtime_ssl_context


def realtime_ssl_for_url(url: str) -> bool | str | ssl.SSLContext | None:
    if url.startswith("ws://"):
        return None
    shared: Final = get_shared_realtime_ssl_context()
    if shared is not False:
        return shared
    unverified: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    unverified.check_hostname = False
    unverified.verify_mode = ssl.CERT_NONE
    return unverified


_REDACTED_API_KEY: Final = "[REDACTED_API_KEY]"
_KEY_PARAMETER_VALUE: Final = re.compile(
    rf"""(?<![\w-])key=(?!{re.escape(_REDACTED_API_KEY)})"""
    + r"""(?:(?P<quote>\\?["'])(?!\s*(?:[,:}\]]|$))(?:(?!(?P=quote))(?:\\[\s\S]|[^"\\])){1,4096}(?P=quote)"""
    + r"""|(?P<open>\\?["'](?!\s*(?:[,:}\]]|$))[ \t]*)?[^&\s"'\\<>]+)"""
)
_URL_KEY_PARAM_VALUE: Final = re.compile(r"(key=)[^&#]*")


def _masked_key_parameter(found: re.Match[str]) -> str:
    quote: Final = found.group("quote")
    if quote:
        return f"key={quote}{_REDACTED_API_KEY}{quote}"
    return f"key={found.group('open') or ''}{_REDACTED_API_KEY}"


def mask_sensitive_info(error_message: _MaskableT) -> _MaskableT | str:
    if not isinstance(error_message, str):
        return error_message
    return _KEY_PARAMETER_VALUE.sub(_masked_key_parameter, error_message)


def _mask_url(url: str) -> str:
    return _URL_KEY_PARAM_VALUE.sub(rf"\1{_REDACTED_API_KEY}", url)


def _decode_as_declared(body: bytes, response: httpx.Response) -> str | None:
    try:
        return body.decode(response.charset_encoding or "utf-8")
    except (LookupError, UnicodeError):
        return None


def decode_error_body(body: bytes, response: httpx.Response) -> str:
    declared: Final = _decode_as_declared(body, response)
    return body.decode("utf-8", errors="replace") if declared is None else declared


def _safe_get_response_text(response: httpx.Response) -> str:
    """Safely read response text, falling back to empty string on decoding errors."""
    try:
        return decode_error_body(response.content, response)
    except Exception:
        return ""


def header_value(headers: Mapping[str, str], name: str) -> str | None:
    """Read one header as ``str | None``; ``httpx.Headers.get`` itself is typed ``Any``."""
    return headers.get(name)


async def _safe_aread_response(response: httpx.Response, timeout: float | None = None) -> bytes:
    """Safely read async response body, falling back to empty bytes on errors."""
    try:
        if timeout is not None:
            return await asyncio.wait_for(response.aread(), timeout=timeout)
        return await response.aread()
    except Exception:
        return b""


def _safe_read_response(response: httpx.Response, timeout: float | None = None) -> bytes:
    """Safely read sync response body, falling back to empty bytes on errors."""
    try:
        if timeout is not None:
            future: Final = _STREAMING_ERROR_BODY_READ_EXECUTOR.submit(response.read)
            try:
                return future.result(timeout=timeout)
            except Exception:
                response.close()
                return b""
        return response.read()
    except Exception:
        return b""


def _raise_masked_sync_error(e: httpx.HTTPStatusError, stream: bool) -> NoReturn:
    """Raise a MaskedHTTPStatusError for sync HTTP handlers."""
    if stream:
        try:
            _body: Final = redact_aws_sigv4_echoes(
                mask_sensitive_info(
                    decode_error_body(
                        _safe_read_response(e.response, timeout=_STREAMING_ERROR_BODY_READ_TIMEOUT_SECONDS),
                        e.response,
                    )
                )
            )
            raise MaskedHTTPStatusError(e, message=_body, text=_body) from None
        finally:
            try:
                e.response.close()
            except Exception:
                pass
    _text: Final = redact_aws_sigv4_echoes(mask_sensitive_info(_safe_get_response_text(e.response)))
    raise MaskedHTTPStatusError(e, message=_text, text=_text) from None


def _same_origin(first: httpx.URL, second: httpx.URL) -> bool:
    return (first.scheme, first.host, first.port) == (second.scheme, second.host, second.port)


async def _with_current_bearer(
    headers: Mapping[str, str] | None, url: str, engine: JwtBearerTokenExchangeEngine
) -> Mapping[str, str] | None:
    auth_key: Final = next((key for key in headers or () if key.lower() == "authorization"), None)
    if headers is None or auth_key is None:
        return headers
    auth_value: Final = headers[auth_key]
    if not auth_value.startswith("Bearer "):
        return headers
    spec: Final = engine.spec_for_access_token(auth_value.removeprefix("Bearer "))
    if spec is None or not _same_origin(httpx.URL(spec.token_url), httpx.URL(url)):
        return headers
    current: Final = await engine.aget_token(spec)
    if not isinstance(current, MintedToken):
        return headers
    return MappingProxyType({**headers, auth_key: f"Bearer {current.access_token.get_secret_value()}"})


async def _with_refreshed_bearer(
    headers: _OptionalRequestHeaders, url: str, engine: JwtBearerTokenExchangeEngine
) -> _OptionalRequestHeaders:
    return await _with_current_bearer(
        headers,  # pyright: ignore[reportArgumentType]  # the refresh reads only a str Authorization value
        url,
        engine,
    )


async def _raise_masked_async_error(e: httpx.HTTPStatusError, stream: bool) -> NoReturn:
    """Raise a MaskedHTTPStatusError for async HTTP handlers."""
    if stream:
        try:
            _body: Final = redact_aws_sigv4_echoes(
                mask_sensitive_info(
                    decode_error_body(
                        await _safe_aread_response(e.response, timeout=_STREAMING_ERROR_BODY_READ_TIMEOUT_SECONDS),
                        e.response,
                    )
                )
            )
            raise MaskedHTTPStatusError(e, message=_body, text=_body) from None
        finally:
            try:
                await e.response.aclose()
            except Exception:
                pass
    _text: Final = redact_aws_sigv4_echoes(mask_sensitive_info(_safe_get_response_text(e.response)))
    raise MaskedHTTPStatusError(e, message=_text, text=_text) from None


_TIMEOUT_PHASES: Final[Mapping[type[httpx.TimeoutException], tuple[str, str]]] = MappingProxyType(
    {
        httpx.ConnectTimeout: ("Connection", "connect"),
        httpx.ReadTimeout: ("Read", "read"),
        httpx.WriteTimeout: ("Write", "write"),
        httpx.PoolTimeout: ("Connection pool", "pool"),
    }
)
_UNKNOWN_TIMEOUT_PHASE: Final = ("Request", "read")
_TIMEOUT_EXTENSION: Final = TypeAdapter(dict[str, float | None])


def _timeout_phase_seconds(error: httpx.TimeoutException, phase: str) -> float | None:
    """The limit httpx enforced for ``phase`` on the request that raised ``error``, from the request itself."""
    return _TIMEOUT_EXTENSION.validate_python(error.request.extensions["timeout"]).get(phase)


def _raise_timeout(error: httpx.TimeoutException, started_at: float) -> NoReturn:
    label, phase = _TIMEOUT_PHASES.get(type(error), _UNKNOWN_TIMEOUT_PHASE)
    seconds: Final = _timeout_phase_seconds(error, phase)
    time_taken: Final = round(time.time() - started_at, 3)
    raise litellm.Timeout(
        message=f"{label} timed out. Timeout passed={seconds}, time taken={time_taken} seconds",
        model="default-model-name",
        llm_provider="litellm-httpx-handler",
    )


class HTTPResponseLimitError(ValueError):
    pass


def _with_utf8_charset(content_type: str) -> str:
    parts: Final = tuple(part.strip() for part in content_type.split(";"))
    kept_params: Final = tuple(part for part in parts[1:] if not part.lower().startswith("charset="))
    return "; ".join((parts[0], *kept_params, "charset=utf-8"))


_CREDENTIAL_HEADERS: Final = frozenset(("authorization", "api-key", "x-api-key", "x-goog-api-key"))
_CREDENTIAL_QUERY_PARAMS: Final = frozenset(("key", "api_key", "api-key"))
_MIN_ECHOED_SECRET_LENGTH: Final = 8
_MIN_LETTERS_ONLY_SECRET_LENGTH: Final = 20


def credential_header_values(headers: Mapping[str, object] | None) -> tuple[str, ...]:
    if headers is None:
        return ()
    return tuple(
        value.rsplit(" ", 1)[-1]
        for name, value in headers.items()
        if isinstance(value, str) and name.lower() in _CREDENTIAL_HEADERS
    )


def _looks_like_a_secret(credential: str) -> bool:
    if len(credential) >= _MIN_LETTERS_ONLY_SECRET_LENGTH:
        return True
    return len(credential) >= _MIN_ECHOED_SECRET_LENGTH and not credential.isalpha()


def mask_echoed_credentials(text: str, credentials: Iterable[str]) -> str:
    secrets: Final = sorted(
        frozenset(credential for credential in credentials if _looks_like_a_secret(credential)),
        key=len,
        reverse=True,
    )
    return functools.reduce(lambda masked, secret: masked.replace(secret, _REDACTED_API_KEY), secrets, text)


def _without_credential_values(headers: httpx.Headers) -> tuple[tuple[str, str], ...]:
    return tuple(
        (name, _REDACTED_API_KEY if name.lower() in _CREDENTIAL_HEADERS else value) for name, value in headers.items()
    )


def _request_credentials(request: httpx.Request) -> tuple[str, ...]:
    query_values: Final = tuple(
        value for name, value in request.url.params.multi_items() if name.lower() in _CREDENTIAL_QUERY_PARAMS
    )
    return (*credential_header_values(request.headers), *query_values)


def _text_httpx_reads(response: httpx.Response) -> str | None:
    try:
        return response.text
    except (httpx.HTTPError, httpx.StreamError, UnicodeError, TypeError, AssertionError):
        return None


def _encoded(text: str, encoding: str) -> bytes | None:
    try:
        return text.encode(encoding)
    except (LookupError, UnicodeError):
        return None


def _body_response(content: bytes, content_type: str | None) -> httpx.Response:
    return httpx.Response(200, content=content, headers={} if content_type is None else {"content-type": content_type})


def _reads_back(content: bytes, content_type: str, text: str) -> bool:
    return _text_httpx_reads(_body_response(content, content_type)) == text


@dataclass(frozen=True, slots=True)
class _RebuiltBody:
    content: bytes
    content_type: str | None


def _rebuilt_body(masked_text: str | None, content: bytes, content_type: str | None) -> _RebuiltBody | None:
    if masked_text is None:
        return None
    upstream: Final = _body_response(content, content_type)
    httpx_text: Final = _text_httpx_reads(upstream)
    if masked_text == httpx_text:
        return None
    utf8: Final = masked_text.encode("utf-8")
    if content_type is None:
        return _RebuiltBody(utf8, None)
    declared: Final = _encoded(masked_text, upstream.charset_encoding or "utf-8")
    if declared is not None and _reads_back(declared, content_type, masked_text):
        return _RebuiltBody(declared, content_type)
    if httpx_text is not None and masked_text == decode_error_body(content, upstream):
        return None
    if _reads_back(utf8, content_type, masked_text):
        return _RebuiltBody(utf8, content_type)
    return _RebuiltBody(utf8, _with_utf8_charset(content_type))


class MaskedHTTPStatusError(httpx.HTTPStatusError):
    def __init__(
        self, original_error: httpx.HTTPStatusError, message: str | None = None, text: str | None = None
    ) -> None:
        # Create a new error with the masked URL
        original_url: Final = str(original_error.request.url)
        masked_url: Final = _mask_url(original_url)
        # Mask the original exception message too (it contains the full URL)
        credentials: Final = _request_credentials(original_error.request)
        masked_original_message: Final = mask_echoed_credentials(
            mask_sensitive_info(str(original_error).replace(original_url, masked_url)), credentials
        )
        masked_message: Final = None if message is None else mask_echoed_credentials(message, credentials)
        masked_text: Final = None if text is None else mask_echoed_credentials(text, credentials)

        # Safely access response content — decompression can fail (e.g. zlib error).
        # `.content` returns already-decoded bytes, so we must strip transport
        # encoding headers before rebuilding the Response (otherwise httpx will
        # try to decode the bytes a second time and raise DecodingError).
        try:
            response_content = redact_aws_sigv4_echoes_in_body(original_error.response.content)
        except Exception:
            response_content = b""

        rebuilt: Final = _rebuilt_body(
            masked_text, response_content, header_value(original_error.response.headers, "content-type")
        )
        content_type: Final = None if rebuilt is None else rebuilt.content_type
        response_headers: Final = (
            *(
                (k, content_type if content_type is not None and k.lower() == "content-type" else v)
                for k, v in original_error.response.headers.items()
                if k.lower() not in ("content-encoding", "content-length")
            ),
            *((("content-length", str(len(response_content))),) if response_content else ()),
        )

        try:
            request_content = original_error.request.content
        except httpx.RequestNotRead:
            request_content = b""

        masked_request: Final = httpx.Request(
            method=original_error.request.method,
            url=masked_url,
            headers=_without_credential_values(original_error.request.headers),
            content=request_content,
        )

        super().__init__(
            message=masked_original_message,
            request=masked_request,
            # Attach the masked request so `response.request` is set — otherwise
            # downstream code that inspects err.response.request (e.g.
            # exception_mapping_utils) hits `RuntimeError: .request not set`.
            response=httpx.Response(
                status_code=original_error.response.status_code,
                content=response_content if rebuilt is None else rebuilt.content,
                headers=response_headers,
                request=masked_request,
            ),
        )
        self.message = masked_message
        self.text = masked_text
        self.status_code = original_error.response.status_code


class _ManagedHeaders(httpx.Headers):
    encoding_was_set: bool = False

    def __setitem__(self, key: str, value: str) -> None:
        super().__setitem__(key, value)
        if key.lower() == "accept-encoding":
            self.encoding_was_set = True

    def update(self, headers: HeaderTypes | None = None) -> None:
        incoming: Final = httpx.Headers(headers)
        super().update(incoming)
        if "accept-encoding" in incoming:
            self.encoding_was_set = True


class _ManagedClientHeaders(BaseClient):
    @property
    def headers(self) -> httpx.Headers:
        return super().headers

    @headers.setter
    def headers(self, headers: HeaderTypes) -> None:
        incoming: Final = httpx.Headers(headers)
        # HTTPX uses this setter both for our constructor defaults and for caller replacements.
        explicit: Final = hasattr(self, "_headers") and "accept-encoding" in incoming
        BaseClient.headers.__set__(self, incoming)
        tracked: Final = _ManagedHeaders(super().headers)
        tracked.encoding_was_set = explicit
        self._headers = tracked


class _ManagedAsyncClient(_ManagedClientHeaders, httpx.AsyncClient):
    pass


class _ManagedSyncClient(_ManagedClientHeaders, httpx.Client):
    pass


def _default_accept_encoding(headers: httpx.Headers, owned: bool) -> bool:
    return "accept-encoding" not in headers or (
        owned and isinstance(headers, _ManagedHeaders) and not headers.encoding_was_set
    )


class AsyncHTTPHandler:
    def __init__(
        self,
        timeout: float | httpx.Timeout | None = None,
        event_hooks: Mapping[str, list[Callable[..., object]]] | None = None,
        concurrent_limit: object = None,  # Kept for backward compatibility, but ignored (no limits)
        client_alias: str | None = None,  # name for client in logs
        ssl_verify: VerifyTypes | None = None,
        shared_session: Optional["ClientSession"] = None,
        transport: httpx.AsyncBaseTransport | None = None,
        follow_redirects: bool = True,
        http2: bool = False,
        token_exchange_engine: JwtBearerTokenExchangeEngine = default_token_exchange_engine,
        client: httpx.AsyncClient | None = None,
        keepalive_timeout: float | None = None,
    ):
        self.timeout = timeout
        self.event_hooks = event_hooks
        self.ssl_verify = ssl_verify
        self.shared_session = shared_session
        self.keepalive_timeout = normalize_keepalive_timeout(keepalive_timeout)
        self.transport = transport
        self.token_exchange_engine = token_exchange_engine
        self.follow_redirects = follow_redirects
        self.http2 = http2
        self._owns_client = client is None
        self._keeps_callers_client = client is not None
        self._client = (
            self.create_client(
                timeout=timeout,
                event_hooks=event_hooks,
                ssl_verify=ssl_verify,
                shared_session=shared_session,
            )
            if client is None
            else client
        )
        self.client_alias = client_alias

    @property
    def client(self) -> httpx.AsyncClient:
        if self._owns_client and self._client.is_closed:
            self._client = self.create_client(
                timeout=self.timeout,
                event_hooks=self.event_hooks,
                ssl_verify=self.ssl_verify,
                shared_session=self.shared_session,
            )
        return self._client

    @client.setter
    def client(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self._owns_client = False

    @property
    def uses_default_accept_encoding(self) -> bool:
        return _default_accept_encoding(self.client.headers, self._owns_client)

    @asynccontextmanager
    async def isolated_transport(
        self,
        transport: httpx.AsyncBaseTransport,
        *,
        mounts: Mapping[str, httpx.AsyncBaseTransport | None] | None,
        ssl_context: ssl.SSLContext,
        http2: bool,
        trust_env: bool,
    ) -> AsyncGenerator["AsyncHTTPHandler", None]:
        """Keep a request's validated destinations out of the shared connection pool."""
        async with httpx.AsyncClient(
            transport=transport,
            mounts=mounts,
            timeout=self.timeout,
            verify=ssl_context,
            headers=get_default_headers(),
            cookies=blocked_cookie_jar(),
            follow_redirects=False,
            http2=http2,
            trust_env=trust_env,
        ) as client:
            yield AsyncHTTPHandler(client=client, timeout=self.timeout)

    def create_client(
        self,
        timeout: float | httpx.Timeout | None,
        event_hooks: HTTPEventHooks | None,
        ssl_verify: VerifyTypes | None = None,
        shared_session: Optional["ClientSession"] = None,
    ) -> httpx.AsyncClient:
        hooks: Final = adropping_signature_rejected_connections(event_hooks)
        if self.transport is not None:
            return _ManagedAsyncClient(
                transport=self.transport,
                event_hooks=hooks,
                timeout=timeout if timeout is not None else _DEFAULT_TIMEOUT,
                headers=get_default_headers(),
                cookies=blocked_cookie_jar(),
                follow_redirects=self.follow_redirects,
                trust_env=False,
            )
        use_http2: Final = _resolve_http2(self.http2, ssl_verify)
        replaces_aiohttp: Final = use_http2 and AsyncHTTPHandler.should_use_aiohttp_transport()
        resolved_keepalive: Final = self.keepalive_timeout
        limits: Final = build_httpx_limits(replaces_aiohttp=replaces_aiohttp, keepalive_timeout=resolved_keepalive)
        # Get unified SSL configuration
        ssl_config: Final = get_ssl_configuration(ssl_verify, http2=use_http2)

        # An SSL certificate used by the requested host to authenticate the client.
        # /path/to/client.pem
        cert: Final = os.getenv("SSL_CERTIFICATE", litellm.ssl_certificate)

        if timeout is None:
            timeout = _DEFAULT_TIMEOUT
        # Create a client with a connection pool

        transport: Final = AsyncHTTPHandler.create_async_transport(
            ssl_context=ssl_config if isinstance(ssl_config, ssl.SSLContext) else None,
            ssl_verify=ssl_config if isinstance(ssl_config, bool) else None,
            shared_session=shared_session,
            http2=use_http2,
            cert=cert,
            limits=limits,
            keepalive_timeout=resolved_keepalive,
        )

        # Get default headers (User-Agent, overridable via LITELLM_USER_AGENT)
        default_headers: Final = get_default_headers()
        trust_env: Final = not (replaces_aiohttp and _aiohttp_env_proxies_disabled())

        return _ManagedAsyncClient(
            transport=transport,
            mounts=AsyncHTTPHandler.create_httpx_proxy_mounts(
                transport, verify=ssl_config, cert=cert, http2=use_http2, limits=limits
            )
            if trust_env
            else None,
            limits=limits,
            event_hooks=hooks,
            timeout=timeout,
            verify=ssl_config,
            cert=cert,
            headers=default_headers,
            cookies=blocked_cookie_jar(),
            follow_redirects=self.follow_redirects,
            http2=use_http2,
            trust_env=trust_env,
        )

    async def close(self):
        # Close the client when you're done with it
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self):
        return self.client

    async def __aexit__(self):
        # close the client when exiting
        await self.close()

    async def get(
        self,
        url: str,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        follow_redirects: bool | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_response_bytes: int | None = None,
        stream: bool = False,
        extensions: Mapping[str, object] | None = None,
    ):
        # Set follow_redirects to UseClientDefault if None
        _follow_redirects: Final = follow_redirects if follow_redirects is not None else USE_CLIENT_DEFAULT
        query: Final = _query_params_of(params).merge(HTTPHandler.extract_query_params(url))
        request_headers: Final = httpx.Headers(headers)  # pyright: ignore[reportArgumentType]  # httpx raises its own TypeError on a non-str value

        if stream:
            return await self._send_streaming_get(
                url, params=query, headers=request_headers, follow_redirects=follow_redirects, timeout=timeout
            )

        if max_response_bytes is not None:
            return await self.get_with_response_limit(
                url,
                params=query,
                headers=request_headers,
                max_bytes=max_response_bytes,
                follow_redirects=self.client.follow_redirects if follow_redirects is None else follow_redirects,
                timeout=self.client.timeout if timeout is None else httpx.Timeout(timeout),
                extensions=extensions,
            )

        response: Final = await self.client.get(
            url,
            params=query,
            headers=request_headers,
            follow_redirects=_follow_redirects,
            timeout=timeout if timeout is not None else USE_CLIENT_DEFAULT,
            extensions=extensions,
        )
        return response

    async def _send_streaming_get(
        self,
        url: str,
        *,
        params: httpx.QueryParams,
        headers: httpx.Headers,
        follow_redirects: bool | None,
        timeout: float | httpx.Timeout | None,
    ) -> httpx.Response:
        start_time: Final = time.time()
        request: Final = self.client.build_request(
            "GET", url, params=params, headers=headers, timeout=USE_CLIENT_DEFAULT if timeout is None else timeout
        )
        try:
            response: Final = await self.client.send(
                request,
                stream=True,
                follow_redirects=USE_CLIENT_DEFAULT if follow_redirects is None else follow_redirects,
            )
            anchor_handler_to(response, self)
            response.raise_for_status()
        except httpx.TimeoutException as e:
            _raise_timeout(e, start_time)
        except httpx.HTTPStatusError as e:
            await _raise_masked_async_error(e, True)
        else:
            return response

    async def get_with_response_limit(
        self,
        url: str,
        *,
        params: httpx.QueryParams | None = None,
        headers: httpx.Headers,
        timeout: httpx.Timeout,
        max_bytes: int,
        follow_redirects: bool,
        extensions: Mapping[str, object] | None = None,
    ) -> httpx.Response:
        """Omit params to preserve the URL's query string, including order and encoding."""
        request: Final = self.client.build_request(
            "GET",
            url,
            headers=MappingProxyType({**headers, "accept-encoding": "identity"}),
            params=params,
            timeout=timeout,
            extensions=extensions,
        )
        response: Final = await self.client.send(request, stream=True, follow_redirects=False)
        return await self._read_with_response_limit(response, max_bytes=max_bytes, follow_redirects=follow_redirects)

    async def _read_with_response_limit(
        self, response: httpx.Response, *, max_bytes: int, follow_redirects: bool, redirects_remaining: int = 10
    ) -> httpx.Response:
        try:
            if response.next_request is not None and follow_redirects:
                if redirects_remaining == 0:
                    raise ValueError("Too many redirects")
                await response.aclose()
                following: Final = await self.client.send(
                    response.next_request, auth=None, stream=True, follow_redirects=False
                )
                return await self._read_with_response_limit(
                    following, max_bytes=max_bytes, follow_redirects=True, redirects_remaining=redirects_remaining - 1
                )
            if response.is_redirect or response.is_error:
                return httpx.Response(response.status_code, headers=response.headers, request=response.request)
            content_encoding: Final = header_value(response.headers, "content-encoding")
            if ("identity" if content_encoding is None else content_encoding).lower() != "identity":
                raise HTTPResponseLimitError("Response size limits require an uncompressed response")
            content_length: Final = header_value(response.headers, "content-length")
            if int("0" if content_length is None else content_length) > max_bytes:
                raise HTTPResponseLimitError("Response exceeds the configured size limit")
            with BytesIO() as body:
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    if body.tell() + len(chunk) > max_bytes:
                        raise HTTPResponseLimitError("Response exceeds the configured size limit")
                    body.write(chunk)
                return httpx.Response(
                    response.status_code, headers=response.headers, content=body.getvalue(), request=response.request
                )
        finally:
            await response.aclose()

    @track_llm_api_timing()
    async def post(
        self,
        url: str,
        data: Mapping[str, object] | str | bytes | None = None,
        json: object = None,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        timeout: float | httpx.Timeout | None = None,
        stream: bool = False,
        logging_obj: LiteLLMLoggingObject | None = None,
        files: RequestFiles | None = None,
        content: _RequestContent | None = None,
        follow_redirects: bool | None = None,
    ):
        start_time: Final = time.time()
        _follow_redirects: Final = follow_redirects if follow_redirects is not None else USE_CLIENT_DEFAULT
        try:
            if timeout is None:
                timeout = self.timeout

            # Prepare data/content parameters to prevent httpx DeprecationWarning (memory leak fix)
            request_data, request_content = _prepare_request_data_and_content(data, content)

            req: Final = _build_request(
                self.client,
                "POST",
                url,
                data=request_data,
                json=json,
                params=params,
                headers=headers,
                timeout=timeout,
                files=files,
                content=request_content,
            )
            response: Final = await self.client.send(req, stream=stream, follow_redirects=_follow_redirects)
            if stream:
                anchor_handler_to(response, self)
            response.raise_for_status()
            return response
        except httpx.ConnectError:
            if self._keeps_callers_client:
                raise
            # Retry the request with a new session if there is a connection error
            new_client: Final = self.create_client(timeout=timeout, event_hooks=self.event_hooks)
            try:
                retried: Final = await self.single_connection_request(
                    url=url,
                    method="POST",
                    client=new_client,
                    data=data,
                    json=json,
                    params=params,
                    headers=headers,
                    stream=stream,
                    content=content,
                    follow_redirects=follow_redirects,
                )
            except BaseException:
                await _close_retry_client(new_client)
                raise
            return await _hand_retry_client_to(retried, new_client)
        except httpx.TimeoutException as e:
            _raise_timeout(e, start_time)
        except httpx.HTTPStatusError as e:
            await _raise_masked_async_error(e, stream)
        except Exception as e:
            raise e

    async def put(
        self,
        url: str,
        data: Mapping[str, object] | str | bytes | None = None,
        json: object = None,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        timeout: float | httpx.Timeout | None = None,
        stream: bool = False,
        content: _RequestContent | None = None,
        follow_redirects: bool | None = None,
    ):
        _follow_redirects: Final = follow_redirects if follow_redirects is not None else USE_CLIENT_DEFAULT
        start_time: Final = time.time()
        try:
            if timeout is None:
                timeout = self.timeout

            # Prepare data/content parameters to prevent httpx DeprecationWarning (memory leak fix)
            request_data, request_content = _prepare_request_data_and_content(data, content)

            req: Final = _build_request(
                self.client,
                "PUT",
                url,
                data=request_data,
                json=json,
                params=params,
                headers=headers,
                timeout=timeout,
                content=request_content,
            )
            response: Final = await self.client.send(req, follow_redirects=_follow_redirects)
            response.raise_for_status()
            return response
        except (httpx.RemoteProtocolError, httpx.ConnectError):
            # Retry the request with a new session if there is a connection error
            new_client: Final = self.create_client(timeout=timeout, event_hooks=self.event_hooks)
            try:
                retry_data, retry_content = _prepare_request_data_and_content(data, content)
                retry: Final = _build_request(
                    new_client,
                    "PUT",
                    url,
                    data=retry_data,
                    json=json,
                    params=params,
                    headers=await _with_refreshed_bearer(headers, url, self.token_exchange_engine),
                    timeout=timeout,
                    content=retry_content,
                )
                retried: Final = await new_client.send(retry, stream=stream, follow_redirects=_follow_redirects)
                try:
                    retried.raise_for_status()
                except httpx.HTTPStatusError as retried_error:
                    await _raise_masked_async_error(retried_error, stream)
            except BaseException:
                await _close_retry_client(new_client)
                raise
            return await _hand_retry_client_to(retried, new_client)
        except httpx.TimeoutException as e:
            _raise_timeout(e, start_time)
        except httpx.HTTPStatusError as e:
            await _raise_masked_async_error(e, stream)
        except Exception as e:
            raise e

    async def patch(
        self,
        url: str,
        data: Mapping[str, object] | str | bytes | None = None,
        json: object = None,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        timeout: float | httpx.Timeout | None = None,
        stream: bool = False,
        content: _RequestContent | None = None,
    ):
        start_time: Final = time.time()
        try:
            if timeout is None:
                timeout = self.timeout

            # Prepare data/content parameters to prevent httpx DeprecationWarning (memory leak fix)
            request_data, request_content = _prepare_request_data_and_content(data, content)

            req: Final = _build_request(
                self.client,
                "PATCH",
                url,
                data=request_data,
                json=json,
                params=params,
                headers=headers,
                timeout=timeout,
                content=request_content,
            )
            response: Final = await self.client.send(req)
            response.raise_for_status()
            return response
        except httpx.ConnectError:
            # Retry the request with a new session if there is a connection error
            new_client: Final = self.create_client(timeout=timeout, event_hooks=self.event_hooks)
            try:
                retried: Final = await self.single_connection_request(
                    url=url,
                    method="PATCH",
                    client=new_client,
                    data=data,
                    json=json,
                    params=params,
                    headers=headers,
                    stream=stream,
                    content=content,
                )
            except BaseException:
                await _close_retry_client(new_client)
                raise
            return await _hand_retry_client_to(retried, new_client)
        except httpx.TimeoutException as e:
            _raise_timeout(e, start_time)
        except httpx.HTTPStatusError as e:
            await _raise_masked_async_error(e, stream)
        except Exception as e:
            raise e

    async def delete(
        self,
        url: str,
        data: Mapping[str, object] | str | bytes | None = None,
        json: object = None,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        timeout: float | httpx.Timeout | None = None,
        stream: bool = False,
        content: _RequestContent | None = None,
    ):
        try:
            if timeout is None:
                timeout = self.timeout

            # Prepare data/content parameters to prevent httpx DeprecationWarning (memory leak fix)
            request_data, request_content = _prepare_request_data_and_content(data, content)

            req: Final = _build_request(
                self.client,
                "DELETE",
                url,
                data=request_data,
                json=json,
                params=params,
                headers=headers,
                timeout=timeout,
                content=request_content,
            )
            response: Final = await self.client.send(req, stream=stream)
            if stream:
                anchor_handler_to(response, self)
            response.raise_for_status()
            return response
        except (httpx.RemoteProtocolError, httpx.ConnectError):
            # Retry the request with a new session if there is a connection error
            new_client: Final = self.create_client(timeout=timeout, event_hooks=self.event_hooks)
            try:
                retried: Final = await self.single_connection_request(
                    url=url,
                    method="DELETE",
                    client=new_client,
                    data=data,
                    json=json,
                    params=params,
                    headers=headers,
                    stream=stream,
                    content=content,
                )
            except BaseException:
                await _close_retry_client(new_client)
                raise
            return await _hand_retry_client_to(retried, new_client)
        except httpx.HTTPStatusError as e:
            await _raise_masked_async_error(e, stream)
        except Exception as e:
            raise e

    async def single_connection_request(
        self,
        url: str,
        method: str,
        client: httpx.AsyncClient,
        data: Mapping[str, object] | str | bytes | None = None,
        json: object = None,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        stream: bool = False,
        content: _RequestContent | None = None,
        follow_redirects: bool | None = None,
    ):
        """
        Making request for a single connection client.

        Used for retrying connection client errors.
        """
        _follow_redirects: Final = follow_redirects if follow_redirects is not None else USE_CLIENT_DEFAULT
        # Prepare data/content parameters to prevent httpx DeprecationWarning (memory leak fix)
        request_data, request_content = _prepare_request_data_and_content(data, content)

        req: Final = _build_request(
            client,
            method,
            url,
            data=request_data,
            json=json,
            params=params,
            headers=await _with_refreshed_bearer(headers, url, self.token_exchange_engine),
            content=request_content,
        )
        response: Final = await client.send(req, stream=stream, follow_redirects=_follow_redirects)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            if not stream:
                raise
            await _raise_masked_async_error(e, stream)
        return response

    # Strong references to finalizer-scheduled client-close tasks. A bare
    # create_task() result may be garbage-collected before it runs, leaving
    # the underlying aiohttp session unclosed ("Unclosed client session").
    # Mirrors LiteLLMAiohttpTransport._background_close_tasks.
    _finalizer_close_tasks: ClassVar[set["asyncio.Task[None]"]] = set()  # mutable-ok: strong refs for pending closes

    @classmethod
    async def _close_client_at_finalization(cls, client: httpx.AsyncClient) -> None:
        try:
            await client.aclose()
        except (OSError, RuntimeError) as exc:
            verbose_logger.debug("Error closing client at finalization: %s", exc)
        finally:
            task: Final = asyncio.current_task()
            if task is not None:
                cls._finalizer_close_tasks.discard(task)

    @classmethod
    def _on_finalizer_close_done(cls, task: "asyncio.Task[None]") -> None:
        cls._finalizer_close_tasks.discard(task)
        if task.cancelled():
            return
        exc: Final = task.exception()
        if exc is not None:
            verbose_logger.debug("Error closing client at finalization: %s", exc)

    def _aiohttp_session_bound_elsewhere(self, loop: asyncio.AbstractEventLoop) -> bool:
        """True when the wrapped aiohttp session is bound to a loop other than
        ``loop`` — awaiting ``aclose()`` here would touch that loop's internals."""
        from litellm.llms.custom_httpx.aiohttp_transport import (
            LiteLLMAiohttpTransport,
        )

        transport: Final = getattr(self._client, "_transport", None)
        if not isinstance(transport, LiteLLMAiohttpTransport):
            return False
        session: Final = transport.client
        if not isinstance(session, ClientSession) or session.closed:
            return False
        return getattr(session, "_loop", None) is not loop

    def _dispose_wrapped_aiohttp_session(self) -> None:
        """Dispose the wrapped aiohttp session when ``aclose()`` cannot run here.

        Finalization either has no running loop, or a loop the session is not
        bound to. Delegating to the transport's lifecycle-aware disposal picks
        the safe path per session state (async close on its own loop, threadsafe
        handoff to a loop running elsewhere, or the synchronous connector
        teardown that flips the flags ``ClientSession.__del__`` checks), so no
        "Unclosed client session" / "Unclosed connector" warnings fire at
        garbage collection.
        """
        from litellm.llms.custom_httpx.aiohttp_transport import (
            LiteLLMAiohttpTransport,
        )

        transport: Final = getattr(self._client, "_transport", None)
        if not isinstance(transport, LiteLLMAiohttpTransport):
            return
        # A shared session (e.g. the proxy's) is never this handler's to close.
        if not getattr(transport, "_owns_session", False):
            return
        session: Final = transport.client
        if isinstance(session, ClientSession) and not session.closed:
            transport._close_recycled_session(session)  # pyright: ignore[reportPrivateUsage]  # deliberate reuse of the transport's lifecycle-aware disposal; an async close can never run in this context

    def __del__(self) -> None:
        try:
            if not _handler_may_close_client(sys.getrefcount(self._client), self._owns_client):
                return
            try:
                loop: Final = asyncio.get_running_loop()
            except RuntimeError:
                # No running loop at finalization time (worker threads after
                # their loop closed, interpreter/worker shutdown, GC in a
                # sync context). An async close can never run here.
                self._dispose_wrapped_aiohttp_session()
                return
            if self._aiohttp_session_bound_elsewhere(loop):
                # GC ran on a live loop (e.g. the app's) but the session
                # belongs to another, possibly dead, loop — awaiting aclose()
                # here is the cross-loop path the transport refuses.
                self._dispose_wrapped_aiohttp_session()
                return
            cls: Final = type(self)
            task: Final = loop.create_task(cls._close_client_at_finalization(self._client))
            cls._finalizer_close_tasks.add(task)
            task.add_done_callback(cls._on_finalizer_close_done)
        except Exception:
            pass

    @staticmethod
    def create_async_transport(
        ssl_context: ssl.SSLContext | None = None,
        ssl_verify: bool | None = None,
        shared_session: Optional["ClientSession"] = None,
        http2: bool = False,
        cert: CertTypes | None = None,
        limits: httpx.Limits = DEFAULT_LIMITS,
        keepalive_timeout: float | None = None,
    ) -> LiteLLMAiohttpTransport | AsyncHTTPTransport | AsyncHTTP2ConnectionSpread | None:
        """
        - Creates a transport for httpx.AsyncClient
            - if litellm.force_ipv4 is True, it will return AsyncHTTPTransport with local_address="0.0.0.0"
            - [Default] It will return AiohttpTransport
            - Users can opt out of using AiohttpTransport by setting litellm.use_aiohttp_transport to False


        Notes on this handler:
        - Why AiohttpTransport?
            - By default, we use AiohttpTransport since it offers much higher throughput and lower latency than httpx.

        - Why force ipv4?
            - Some users have seen httpx ConnectionError when using ipv6 - forcing ipv4 resolves the issue for them
        """
        #########################################################
        # AIOHTTP TRANSPORT is off by default
        #########################################################
        if not http2 and AsyncHTTPHandler.should_use_aiohttp_transport():
            return AsyncHTTPHandler.create_aiohttp_transport(
                ssl_context=ssl_context,
                ssl_verify=ssl_verify,
                shared_session=shared_session,
                keepalive_timeout=keepalive_timeout,
            )

        #########################################################
        # HTTPX TRANSPORT is used when aiohttp is not installed
        #########################################################
        effective_limits: Final = (
            httpx.Limits(
                max_connections=limits.max_connections,
                max_keepalive_connections=limits.max_keepalive_connections,
                keepalive_expiry=normalized_timeout,
            )
            if (normalized_timeout := normalize_keepalive_timeout(keepalive_timeout)) is not None
            and limits.keepalive_expiry != normalized_timeout
            else limits
        )
        return AsyncHTTPHandler._create_httpx_transport(
            http2=http2,
            verify=ssl_context if ssl_context is not None else ssl_verify is not False,
            cert=cert,
            limits=effective_limits,
        )

    _create_async_transport = create_async_transport

    @staticmethod
    def should_use_aiohttp_transport() -> bool:
        """
        AiohttpTransport is the default transport for litellm.

        Httpx can be used by the following
            - litellm.disable_aiohttp_transport = True
            - os.getenv("DISABLE_AIOHTTP_TRANSPORT") = "True"
        """
        import os

        from litellm.secret_managers.main import str_to_bool

        if http2_enabled():
            verbose_logger.debug("LITELLM_HTTP2 enabled, using httpx transport (aiohttp has no HTTP/2 support)")
            return False

        #########################################################
        # Check if user disabled aiohttp transport
        ########################################################
        if (
            litellm.disable_aiohttp_transport is True
            or str_to_bool(os.getenv("DISABLE_AIOHTTP_TRANSPORT", "False")) is True
        ):
            return False

        #########################################################
        # Default: Use AiohttpTransport
        ########################################################
        verbose_logger.debug("Using AiohttpTransport...")
        return True

    _should_use_aiohttp_transport = should_use_aiohttp_transport

    @staticmethod
    def _get_ssl_connector_kwargs(
        ssl_verify: bool | None = None,
        ssl_context: ssl.SSLContext | None = None,
    ) -> _TCPConnectorKwargs:
        """
        Helper method to get SSL connector initialization arguments for aiohttp TCPConnector.

        SSL Configuration Priority:
        1. If ssl_context is provided -> use the custom SSL context
        2. If ssl_verify is False -> disable SSL verification (ssl=False)

        Returns:
            Dict with appropriate SSL configuration for TCPConnector
        """
        connector_kwargs: Final[_TCPConnectorKwargs] = {
            "local_addr": ("0.0.0.0", 0) if litellm.force_ipv4 else None,
        }

        if ssl_context is not None:
            # Priority 1: Use the provided custom SSL context
            connector_kwargs["ssl"] = ssl_context
        elif ssl_verify is False:
            # Priority 2: Explicitly disable SSL verification
            connector_kwargs["ssl"] = False

        return connector_kwargs

    @staticmethod
    def create_aiohttp_transport(
        ssl_verify: bool | None = None,
        ssl_context: ssl.SSLContext | None = None,
        shared_session: Optional["ClientSession"] = None,
        keepalive_timeout: float | None = None,
    ) -> LiteLLMAiohttpTransport:
        """
        Creates an AiohttpTransport with RequestNotRead error handling

        Note: aiohttp TCPConnector ssl parameter accepts:
        - SSLContext: custom SSL context
        - False: disable SSL verification
        """
        from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
        from litellm.secret_managers.main import str_to_bool

        connector_kwargs = AsyncHTTPHandler._get_ssl_connector_kwargs(ssl_verify=ssl_verify, ssl_context=ssl_context)
        #########################################################
        # Check if user enabled aiohttp trust env
        # use for HTTP_PROXY, HTTPS_PROXY, etc.
        ########################################################
        trust_env: bool = litellm.aiohttp_trust_env
        if str_to_bool(os.getenv("AIOHTTP_TRUST_ENV", "False")) is True:
            trust_env = True

        #########################################################
        # Determine SSL config to pass to transport for per-request override
        # This ensures ssl_verify works even with shared sessions
        #########################################################
        ssl_for_transport: bool | ssl.SSLContext | None = None
        if ssl_context is not None:
            ssl_for_transport = ssl_context
        elif ssl_verify is False:
            ssl_for_transport = False

        verbose_logger.debug("Creating AiohttpTransport...")

        explicit_keepalive_timeout: Final = normalize_keepalive_timeout(keepalive_timeout)
        effective_keepalive_timeout: Final[float] = resolve_keepalive_timeout(
            keepalive_timeout=explicit_keepalive_timeout,
            shared_session=shared_session,
        )
        transport_connector_kwargs: Final[_TCPConnectorKwargs] = {
            "keepalive_timeout": effective_keepalive_timeout,
            "ttl_dns_cache": AIOHTTP_TTL_DNS_CACHE,
            **connector_kwargs,
        }
        if AIOHTTP_NEEDS_CLEANUP_CLOSED:
            transport_connector_kwargs["enable_cleanup_closed"] = True
        if AIOHTTP_CONNECTOR_LIMIT > 0:
            transport_connector_kwargs["limit"] = AIOHTTP_CONNECTOR_LIMIT
        if AIOHTTP_CONNECTOR_LIMIT_PER_HOST > 0:
            transport_connector_kwargs["limit_per_host"] = AIOHTTP_CONNECTOR_LIMIT_PER_HOST
        # Returns None when SO_KEEPALIVE is disabled or aiohttp is too old to
        # accept socket_factory — version detection lives inside the builder.
        socket_factory: Final = build_aiohttp_keepalive_socket_factory()
        if socket_factory is not None:
            transport_connector_kwargs["socket_factory"] = socket_factory

        def session_factory() -> ClientSession:
            return ClientSession(
                connector=TCPConnector(**transport_connector_kwargs),
                cookie_jar=DummyCookieJar(),
                trust_env=trust_env,
                trace_configs=[build_pool_wait_trace_config()],
            )

        matched_session: Final = _select_matching_shared_session(
            shared_session=shared_session,
            expected_keepalive_timeout=effective_keepalive_timeout,
        )
        if matched_session is not None:
            verbose_logger.debug("SHARED SESSION: Reusing existing ClientSession (ID: %s)", id(matched_session))
            return LiteLLMAiohttpTransport(
                client=matched_session,
                ssl_verify=ssl_for_transport,
                owns_session=False,
                session_factory=session_factory,
            )

        # Create new session only if none provided or existing one is invalid
        verbose_logger.debug("NEW SESSION: Creating new ClientSession (no shared session provided)")
        return LiteLLMAiohttpTransport(
            client=session_factory,
            ssl_verify=ssl_for_transport,
        )

    _create_aiohttp_transport = create_aiohttp_transport

    @staticmethod
    def _create_httpx_transport(
        http2: bool = False,
        verify: ssl.SSLContext | bool = True,
        cert: CertTypes | None = None,
        limits: httpx.Limits = DEFAULT_LIMITS,
    ) -> AsyncHTTPTransport | AsyncHTTP2ConnectionSpread | None:
        """
        Creates an AsyncHTTPTransport

        - If HTTP/2 is on, it spreads requests over as many HTTP/2 connections as the stream limit needs
        - If force_ipv4 is True, it will create an AsyncHTTPTransport with local_address set to "0.0.0.0"
        - [Default] Otherwise it will return None
        """
        local_address: Final = _IPV4_LOCAL_ADDRESS if litellm.force_ipv4 else None
        transport_verify: Final = (
            _httpx_default_verify_unless_configured(verify)
            if litellm.force_ipv4 and not AsyncHTTPHandler.should_use_aiohttp_transport()
            else verify
        )
        if http2 or http2_enabled():
            drain_http2_connections_on_graceful_goaway()
            return AsyncHTTP2ConnectionSpread(
                lambda lane_limits: AsyncHTTPTransport(
                    local_address=local_address, verify=transport_verify, cert=cert, http2=True, limits=lane_limits
                ),
                limits,
            )
        if litellm.force_ipv4:
            return AsyncHTTPTransport(local_address=local_address, verify=transport_verify, cert=cert, limits=limits)
        return None

    @staticmethod
    def create_httpx_proxy_mounts(
        transport: LiteLLMAiohttpTransport | AsyncHTTPTransport | AsyncHTTP2ConnectionSpread | None,
        verify: VerifyTypes,
        cert: CertTypes | None,
        http2: bool = False,
        limits: httpx.Limits = DEFAULT_LIMITS,
    ) -> Mapping[str, httpx.AsyncBaseTransport | None] | None:
        if not isinstance(transport, (AsyncHTTPTransport, AsyncHTTP2ConnectionSpread)):
            return None
        if http2 or http2_enabled():
            return _environment_proxy_mounts(
                lambda proxy_url: AsyncHTTP2ConnectionSpread(
                    lambda lane_limits: AsyncHTTPTransport(
                        proxy=proxy_url, verify=verify, cert=cert, http2=True, limits=lane_limits
                    ),
                    limits,
                )
            )
        return _environment_proxy_mounts(
            lambda proxy_url: AsyncHTTPTransport(proxy=proxy_url, verify=verify, cert=cert, limits=limits)
        )

    _create_httpx_proxy_mounts = create_httpx_proxy_mounts


class HTTPHandler:
    def __init__(
        self,
        timeout: float | httpx.Timeout | None = None,
        concurrent_limit: object = None,  # Kept for backward compatibility, but ignored (no limits)
        client: httpx.Client | None = None,
        ssl_verify: bool | str | None = None,
        disable_default_headers: bool
        | None = False,  # arize phoenix returns different API responses when user agent header in request
        follow_redirects: bool = True,
    ):
        self.timeout = timeout
        self.ssl_verify = ssl_verify
        self.disable_default_headers = disable_default_headers
        self.follow_redirects = follow_redirects
        self._owns_client = client is None
        self._heal_lock = threading.Lock()
        self._client = self.create_client() if client is None else client

    def create_client(self) -> httpx.Client:
        use_http2: Final = http2_enabled()
        if use_http2:
            drain_http2_connections_on_graceful_goaway()
        # Get unified SSL configuration
        ssl_config: Final = get_ssl_configuration(self.ssl_verify, http2=use_http2)

        # An SSL certificate used by the requested host to authenticate the client.
        # /path/to/client.pem
        cert: Final = os.getenv("SSL_CERTIFICATE", litellm.ssl_certificate)

        # Get default headers (User-Agent, overridable via LITELLM_USER_AGENT)
        default_headers: Final = get_default_headers() if not self.disable_default_headers else None

        transport: Final = self._create_sync_transport(verify=ssl_config, cert=cert, http2=use_http2)

        # Create a client with a connection pool
        return _ManagedSyncClient(
            transport=transport,
            mounts=self._create_sync_proxy_mounts(transport, verify=ssl_config, cert=cert, http2=use_http2),
            timeout=self.timeout if self.timeout is not None else _DEFAULT_TIMEOUT,
            verify=ssl_config,
            cert=cert,
            headers=default_headers,
            cookies=blocked_cookie_jar(),
            follow_redirects=self.follow_redirects,
            http2=use_http2,
            event_hooks=dropping_signature_rejected_connections(first_output_deadline_hooks()),
        )

    @property
    def client(self) -> httpx.Client:
        if self._owns_client and self._client.is_closed:
            with self._heal_lock:
                if self._owns_client and self._client.is_closed:
                    self._client = self.create_client()
        return self._client

    @client.setter
    def client(self, client: httpx.Client) -> None:
        self._client = client
        self._owns_client = False

    @property
    def uses_default_accept_encoding(self) -> bool:
        return _default_accept_encoding(self.client.headers, self._owns_client)

    def close(self):
        # Close the client when you're done with it
        if self._owns_client:
            self._client.close()

    def get(
        self,
        url: str,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        follow_redirects: bool | None = None,
        timeout: float | httpx.Timeout | None = None,
        stream: bool = False,
        max_response_bytes: int | None = None,
        extensions: Mapping[str, object] | None = None,
    ):
        # Set follow_redirects to UseClientDefault if None
        _follow_redirects: Final = follow_redirects if follow_redirects is not None else USE_CLIENT_DEFAULT
        query: Final = _query_params_of(params).merge(self.extract_query_params(url))

        if stream:
            return self._send_streaming_get(
                url, params=query, headers=headers, follow_redirects=follow_redirects, timeout=timeout
            )

        if max_response_bytes is not None:
            return self._get_with_response_limit(
                url,
                params=query,
                headers=headers,
                max_bytes=max_response_bytes,
                follow_redirects=self.client.follow_redirects if follow_redirects is None else follow_redirects,
                timeout=self.client.timeout if timeout is None else httpx.Timeout(timeout),
            )

        response: Final = self.client.get(
            url,
            params=query,
            headers=headers,  # pyright: ignore[reportArgumentType]  # httpx raises its own TypeError on a non-str value
            follow_redirects=_follow_redirects,
            timeout=timeout if timeout is not None else USE_CLIENT_DEFAULT,
            extensions=extensions,
        )

        return response

    def _get_with_response_limit(
        self,
        url: str,
        *,
        params: httpx.QueryParams,
        headers: _OptionalRequestHeaders,
        timeout: httpx.Timeout,
        max_bytes: int,
        follow_redirects: bool,
    ) -> httpx.Response:
        request: Final = _build_request(
            self.client,
            "GET",
            url,
            headers=MappingProxyType({**(headers or {}), "accept-encoding": "identity"}),
            params=params,
            timeout=timeout,
        )
        response: Final = self.client.send(request, stream=True, follow_redirects=False)
        return self._read_with_response_limit(response, max_bytes=max_bytes, follow_redirects=follow_redirects)

    def _next_redirect_hop(self, hop: httpx.Response) -> httpx.Response:
        if hop.next_request is None:
            return hop
        hop.close()
        return self.client.send(hop.next_request, auth=None, stream=True, follow_redirects=False)

    def _last_redirect_hop(self, response: httpx.Response, *, follow_redirects: bool) -> httpx.Response:
        hop = response  # rebind-ok: walks the redirect chain without recursion
        for _ in range(10):
            if hop.next_request is None or not follow_redirects:
                return hop
            hop = self._next_redirect_hop(hop)
        if hop.next_request is None or not follow_redirects:
            return hop
        hop.close()
        raise ValueError("Too many redirects")

    def _read_with_response_limit(
        self, response: httpx.Response, *, max_bytes: int, follow_redirects: bool
    ) -> httpx.Response:
        final: Final = self._last_redirect_hop(response, follow_redirects=follow_redirects)
        try:
            if final.is_redirect or final.is_error:
                return httpx.Response(final.status_code, headers=final.headers, request=final.request)
            content_encoding: Final = header_value(final.headers, "content-encoding")
            if ("identity" if content_encoding is None else content_encoding).lower() != "identity":
                raise HTTPResponseLimitError("Response size limits require an uncompressed response")
            content_length: Final = header_value(final.headers, "content-length")
            if int("0" if content_length is None else content_length) > max_bytes:
                raise HTTPResponseLimitError("Response exceeds the configured size limit")
            with BytesIO() as body:
                for chunk in final.iter_bytes(chunk_size=65536):
                    if body.tell() + len(chunk) > max_bytes:
                        raise HTTPResponseLimitError("Response exceeds the configured size limit")
                    body.write(chunk)
                return httpx.Response(
                    final.status_code, headers=final.headers, content=body.getvalue(), request=final.request
                )
        finally:
            final.close()

    def _send_streaming_get(
        self,
        url: str,
        *,
        params: httpx.QueryParams,
        headers: _OptionalRequestHeaders,
        follow_redirects: bool | None,
        timeout: float | httpx.Timeout | None,
    ) -> httpx.Response:
        start_time: Final = time.time()
        request: Final = _build_request(
            self.client,
            "GET",
            url,
            params=params,
            headers=headers,
            timeout=USE_CLIENT_DEFAULT if timeout is None else timeout,
        )
        try:
            response: Final = self.client.send(
                request,
                stream=True,
                follow_redirects=USE_CLIENT_DEFAULT if follow_redirects is None else follow_redirects,
            )
            anchor_handler_to(response, self)
            response.raise_for_status()
        except httpx.TimeoutException as e:
            _raise_timeout(e, start_time)
        except httpx.HTTPStatusError as e:
            _raise_masked_sync_error(e, True)
        else:
            return response

    @staticmethod
    def extract_query_params(url: str) -> dict[str, str]:
        """
        Parse a URL’s query-string into a dict.

        :param url: full URL, e.g. "https://.../path?foo=1&bar=2"
        :return: {"foo": "1", "bar": "2"}
        """
        from urllib.parse import parse_qsl, urlsplit

        parts: Final = urlsplit(url)
        return dict(parse_qsl(parts.query))

    def post(
        self,
        url: str,
        data: Mapping[str, object] | str | bytes | None = None,
        json: object = None,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        stream: bool = False,
        timeout: float | httpx.Timeout | None = None,
        files: dict | RequestFiles | None = None,
        content: _RequestContent | None = None,
        logging_obj: LiteLLMLoggingObject | None = None,
    ):
        start_time: Final = time.time()
        try:
            # Prepare data/content parameters to prevent httpx DeprecationWarning (memory leak fix)
            request_data, request_content = _prepare_request_data_and_content(data, content)

            if timeout is not None:
                req = _build_request(
                    self.client,
                    "POST",
                    url,
                    data=request_data,
                    json=json,
                    params=params,
                    headers=headers,
                    timeout=timeout,
                    files=files,
                    content=request_content,
                )
            else:
                req = _build_request(
                    self.client,
                    "POST",
                    url,
                    data=request_data,
                    json=json,
                    params=params,
                    headers=headers,
                    files=files,
                    content=request_content,
                )
            response: Final = self.client.send(req, stream=stream)
            if stream:
                anchor_handler_to(response, self)
            response.raise_for_status()
            return response
        except httpx.TimeoutException as e:
            _raise_timeout(e, start_time)
        except httpx.HTTPStatusError as e:
            _raise_masked_sync_error(e, stream)
        except Exception as e:
            raise e

    def patch(
        self,
        url: str,
        data: Mapping[str, object] | str | bytes | None = None,
        json: object = None,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        stream: bool = False,
        timeout: float | httpx.Timeout | None = None,
        content: _RequestContent | None = None,
    ):
        start_time: Final = time.time()
        try:
            # Prepare data/content parameters to prevent httpx DeprecationWarning (memory leak fix)
            request_data, request_content = _prepare_request_data_and_content(data, content)

            if timeout is not None:
                req = _build_request(
                    self.client,
                    "PATCH",
                    url,
                    data=request_data,
                    json=json,
                    params=params,
                    headers=headers,
                    timeout=timeout,
                    content=request_content,
                )
            else:
                req = _build_request(
                    self.client,
                    "PATCH",
                    url,
                    data=request_data,
                    json=json,
                    params=params,
                    headers=headers,
                    content=request_content,
                )
            response: Final = self.client.send(req, stream=stream)
            if stream:
                anchor_handler_to(response, self)
            response.raise_for_status()
            return response
        except httpx.TimeoutException as e:
            _raise_timeout(e, start_time)
        except httpx.HTTPStatusError as e:
            _raise_masked_sync_error(e, stream)
        except Exception as e:
            raise e

    def put(
        self,
        url: str,
        data: Mapping[str, object] | str | bytes | None = None,
        json: object = None,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        stream: bool = False,
        timeout: float | httpx.Timeout | None = None,
        content: _RequestContent | None = None,
    ):
        start_time: Final = time.time()
        try:
            # Prepare data/content parameters to prevent httpx DeprecationWarning (memory leak fix)
            request_data, request_content = _prepare_request_data_and_content(data, content)

            if timeout is not None:
                req = _build_request(
                    self.client,
                    "PUT",
                    url,
                    data=request_data,
                    json=json,
                    params=params,
                    headers=headers,
                    timeout=timeout,
                    content=request_content,
                )
            else:
                req = _build_request(
                    self.client,
                    "PUT",
                    url,
                    data=request_data,
                    json=json,
                    params=params,
                    headers=headers,
                    content=request_content,
                )
            response: Final = self.client.send(req, stream=stream)
            if stream:
                anchor_handler_to(response, self)
            return response
        except httpx.TimeoutException as e:
            _raise_timeout(e, start_time)
        except httpx.HTTPStatusError as e:
            _raise_masked_sync_error(e, stream)
        except Exception as e:
            raise e

    def delete(
        self,
        url: str,
        data: Mapping[str, object] | str | bytes | None = None,
        json: object = None,
        params: _RequestParams | None = None,
        headers: _OptionalRequestHeaders = None,
        timeout: float | httpx.Timeout | None = None,
        stream: bool = False,
        content: _RequestContent | None = None,
    ):
        start_time: Final = time.time()
        try:
            # Prepare data/content parameters to prevent httpx DeprecationWarning (memory leak fix)
            request_data, request_content = _prepare_request_data_and_content(data, content)

            if timeout is not None:
                req = _build_request(
                    self.client,
                    "DELETE",
                    url,
                    data=request_data,
                    json=json,
                    params=params,
                    headers=headers,
                    timeout=timeout,
                    content=request_content,
                )
            else:
                req = _build_request(
                    self.client,
                    "DELETE",
                    url,
                    data=request_data,
                    json=json,
                    params=params,
                    headers=headers,
                    content=request_content,
                )
            response: Final = self.client.send(req, stream=stream)
            if stream:
                anchor_handler_to(response, self)
            response.raise_for_status()
            return response
        except httpx.TimeoutException as e:
            _raise_timeout(e, start_time)
        except httpx.HTTPStatusError as e:
            _raise_masked_sync_error(e, stream)
        except Exception as e:
            raise e

    def __del__(self) -> None:
        try:
            if _handler_may_close_client(sys.getrefcount(self._client), self._owns_client):
                self._client.close()
        except Exception:
            pass

    @staticmethod
    def _create_sync_transport(verify: VerifyTypes, cert: CertTypes | None, http2: bool) -> HTTPTransport | None:
        """
        Create an HTTP transport with IPv4 only if litellm.force_ipv4 is True.
        Otherwise, return litellm.sync_transport or None.

        Some users have seen httpx ConnectionError when using ipv6 - forcing ipv4 resolves the issue for them
        """
        if litellm.force_ipv4:
            return HTTPTransport(
                local_address=_IPV4_LOCAL_ADDRESS,
                verify=_httpx_default_verify_unless_configured(verify),
                cert=cert,
                http2=http2,
            )
        return getattr(litellm, "sync_transport", None)

    @staticmethod
    def _create_sync_proxy_mounts(
        transport: httpx.BaseTransport | None,
        verify: VerifyTypes,
        cert: CertTypes | None,
        http2: bool,
    ) -> Mapping[str, httpx.BaseTransport | None] | None:
        if transport is None or transport is getattr(litellm, "sync_transport", None):
            return None
        return _environment_proxy_mounts(
            lambda proxy_url: HTTPTransport(proxy=proxy_url, verify=verify, cert=cert, http2=http2)
        )


def get_async_httpx_client(
    llm_provider: LlmProviders | httpxSpecialProvider | str,
    params: Mapping[str, Any] | None = None,
    shared_session: Optional["ClientSession"] = None,
    keepalive_timeout: float | None = None,
) -> AsyncHTTPHandler:
    """
    Retrieves the async HTTP client from the cache
    If not present, creates a new client

    Caches the new client and returns it.
    """
    explicit_keepalive_timeout: Final = normalize_keepalive_timeout(
        keepalive_timeout
        if keepalive_timeout is not None
        else (params.get("keepalive_timeout") if params is not None else None)
    )
    effective_keepalive_timeout: Final[float] = resolve_keepalive_timeout(
        keepalive_timeout=explicit_keepalive_timeout,
        shared_session=shared_session,
    )

    _params_key_name = ""
    if params is not None:
        for key, value in params.items():
            if key == "keepalive_timeout":
                continue
            try:
                _params_key_name += f"{key}_{value}"
            except Exception:
                pass

    _keepalive_key_part: Final = (
        f"keepalive_timeout_{effective_keepalive_timeout}"
        if effective_keepalive_timeout != float(AIOHTTP_KEEPALIVE_TIMEOUT)
        else ""
    )
    _session_in_use: Final = _select_matching_shared_session(
        shared_session=shared_session,
        expected_keepalive_timeout=effective_keepalive_timeout,
    )
    _transport_key_part: Final = "" if AsyncHTTPHandler.should_use_aiohttp_transport() else "aiohttp_transport_off"
    _shared_session_key_part: Final = (
        f"shared_session_{id(_session_in_use)}" if _session_in_use is not None and not _transport_key_part else ""
    )
    _cache_key_name: Final = (
        "async_httpx_client"
        + _params_key_name
        + _keepalive_key_part
        + _transport_key_part
        + _shared_session_key_part
        + llm_provider
    )

    # Lazily initialize the global in-memory client cache to avoid relying on
    # litellm globals being fully populated during import time.
    cache = getattr(litellm, "in_memory_llm_clients_cache", None)
    if cache is None:
        from litellm.caching.llm_caching_handler import LLMClientCache

        cache = LLMClientCache()
        setattr(litellm, "in_memory_llm_clients_cache", cache)

    _cached_client: Final = cache.get_cache(_cache_key_name)
    if _cached_client:
        return _cached_client

    if params is not None:
        # Filter out params that are only used for cache key, not for AsyncHTTPHandler.__init__
        handler_params: Final = {
            k: v for k, v in params.items() if k not in ("disable_aiohttp_transport", "keepalive_timeout")
        }
        handler_params["shared_session"] = shared_session
        if explicit_keepalive_timeout is not None:
            handler_params["keepalive_timeout"] = explicit_keepalive_timeout
        _new_client = AsyncHTTPHandler(**handler_params)
    else:
        _new_client = AsyncHTTPHandler(
            timeout=default_cached_client_timeout(),
            shared_session=shared_session,
            keepalive_timeout=explicit_keepalive_timeout,
        )

    cache.set_cache(
        key=_cache_key_name,
        value=_new_client,
        ttl=_DEFAULT_TTL_FOR_HTTPX_CLIENTS,
        litellm_owned_client=True,
    )
    return _new_client


def get_httpx_client(params: dict | None = None) -> HTTPHandler:
    """
    Retrieves the HTTP client from the cache
    If not present, creates a new client

    Caches the new client and returns it.
    """
    _params_key_name = ""
    if params is not None:
        for key, value in params.items():
            try:
                _params_key_name += f"{key}_{value}"
            except Exception:
                pass

    _cache_key_name: Final = "httpx_client" + _params_key_name

    # Lazily initialize the global in-memory client cache to avoid relying on
    # litellm globals being fully populated during import time.
    cache = getattr(litellm, "in_memory_llm_clients_cache", None)
    if cache is None:
        from litellm.caching.llm_caching_handler import LLMClientCache

        cache = LLMClientCache()
        setattr(litellm, "in_memory_llm_clients_cache", cache)

    _cached_client: Final = cache.get_cache(_cache_key_name, loop_bound=False)
    if _cached_client:
        return _cached_client

    if params is not None:
        # Filter out params that are only used for cache key, not for HTTPHandler.__init__
        handler_params: Final = {k: v for k, v in params.items() if k != "disable_aiohttp_transport"}
        _new_client = HTTPHandler(**handler_params)
    else:
        _new_client = HTTPHandler(timeout=default_cached_client_timeout())

    cache.set_cache(
        key=_cache_key_name,
        value=_new_client,
        ttl=_DEFAULT_TTL_FOR_HTTPX_CLIENTS,
        litellm_owned_client=True,
        loop_bound=False,
    )
    return _new_client


_get_httpx_client = get_httpx_client


def handler_for_httpx_client(client: httpx.Client | httpx.AsyncClient) -> HTTPHandler | AsyncHTTPHandler:
    return AsyncHTTPHandler(client=client) if isinstance(client, httpx.AsyncClient) else HTTPHandler(client=client)
