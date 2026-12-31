"""
URL validation for user-controlled URLs.

Use validate_url() before fetching any URL that originates from user
input (image_url, file_url, spec_path, etc.) to prevent SSRF attacks.

validate_url() resolves DNS once, validates all IPs, and rewrites the
URL to connect to the validated IP directly — no TOCTOU gap, no DNS
rebinding. Redirects are followed manually with validation at each hop.

Admins can opt out via two ``litellm`` globals (wired from proxy config):

- ``litellm.user_url_validation`` (bool, default True): master switch.
  When False, ``safe_get``/``async_safe_get`` perform a plain fetch with
  no DNS check, no block list, and no rewrite.
- ``litellm.user_url_allowed_hosts`` (List[str], default []): per-host
  allowlist. Entries are ``hostname`` or ``hostname:port`` (IPv6 hosts as
  ``[addr]`` / ``[addr]:port``). Matching hosts skip the blocked-networks
  check but still resolve DNS and still rewrite HTTP to the resolved IP.
"""

import asyncio
import os
import re
import socket
from collections.abc import Collection, Mapping, Sequence
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network
from types import MappingProxyType
from typing import Final, Protocol, TypeAlias
from urllib.parse import quote, unquote_plus, urlparse, urlsplit, urlunparse

import httpx
from typing_extensions import ReadOnly, TypedDict, Unpack

import litellm
from litellm._logging import verbose_logger
from litellm.constants import REDACTED_HEADER_VALUE

_SockAddr = tuple[str, int] | tuple[str, int, int, int] | tuple[int, bytes]


class _LocationHeaderView(TypedDict):
    location: ReadOnly[object]


class _ResponseView(TypedDict):
    response: ReadOnly[httpx.Response]


class _UrlFetcher(Protocol):
    """The slice of ``httpx.Client`` / ``HTTPHandler`` that ``safe_get`` drives."""

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        follow_redirects: bool = False,
        timeout: float | httpx.Timeout | None = None,
        max_response_bytes: int | None = None,
        extensions: Mapping[str, object] | None = None,
    ) -> httpx.Response: ...


class _AsyncUrlFetcher(Protocol):
    """The slice of ``httpx.AsyncClient`` / ``AsyncHTTPHandler`` that ``async_safe_get`` drives."""

    async def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        follow_redirects: bool = False,
        timeout: float | httpx.Timeout | None = None,
        max_response_bytes: int | None = None,
        extensions: Mapping[str, object] | None = None,
    ) -> httpx.Response: ...


class _FetcherView(TypedDict):
    fetcher: ReadOnly[_UrlFetcher]


class _AsyncFetcherView(TypedDict):
    fetcher: ReadOnly[_AsyncUrlFetcher]


class _FetchOptions(TypedDict, total=False):
    headers: ReadOnly[dict[str, str]]
    follow_redirects: ReadOnly[bool]
    timeout: ReadOnly[float | httpx.Timeout | None]
    max_response_bytes: ReadOnly[int | None]
    extensions: ReadOnly[Mapping[str, object] | None]


class _AsyncFetchOptions(_FetchOptions, total=False):
    pass


# Cloud-internal IPs that ``ip.is_global`` can report as public. Everything
# else non-public is caught by ``not ip.is_global`` (RFC 6890, as implemented
# by Python's ``ipaddress`` module). Older Python patch releases (3.12.2, for
# one) treat most of 192.0.0.0/24 as global, so it is listed to block it everywhere.
_CLOUD_METADATA_EXCEPTIONS: Final = [
    ip_network("168.63.129.16/32"),  # Azure Wire Server
    ip_network("192.0.0.0/24"),
]
_NAT64_WELL_KNOWN_PREFIX: Final = ip_network("64:ff9b::/96")  # RFC 6052

_ALLOWED_SCHEMES: Final = ("http", "https")


class SSRFError(ValueError):
    """Raised when a URL targets a blocked network."""


class OutboundDNSResolutionError(SSRFError):
    """Raised when a DNS lookup fails to produce a usable address."""


_KEY_QUERY_NAMES: Final = frozenset({"key", "api_key"})


_URL_DELIMITERS: Final = re.compile(r"[?&#]")
_PIECE_AFTER_DELIMITER: Final = re.compile(r"(?<=[?&#])[^?&#]*")


def _is_key_pair(text: str) -> bool:
    name, equals, _ = text.partition("=")
    return bool(equals) and name in _KEY_QUERY_NAMES


def holds_a_key(text: str) -> bool:
    return any(_is_key_pair(piece) for piece in _URL_DELIMITERS.split(unquote_plus(text)))


def _redacted_piece(piece: str) -> str:
    if not holds_a_key(piece):
        return piece
    name, equals, _ = piece.partition("=")
    if equals and not holds_a_key(name):
        return f"{name}={REDACTED_HEADER_VALUE}"
    return REDACTED_HEADER_VALUE


def redact_key_params_anywhere(url: str) -> str:
    return _PIECE_AFTER_DELIMITER.sub(lambda found: _redacted_piece(found.group(0)), url)


def _redacted_value_piece(piece: str) -> str:
    name, equals, _ = piece.partition("=")
    if holds_a_key(name) or (not equals and holds_a_key(piece)):
        return REDACTED_HEADER_VALUE
    return f"{name}={REDACTED_HEADER_VALUE}" if equals else piece


def redact_param_values_anywhere(url: str) -> str:
    return _PIECE_AFTER_DELIMITER.sub(lambda found: _redacted_value_piece(found.group(0)), url)


def redact_key_query(query: str) -> str:
    return "&".join(_redacted_piece(segment) for segment in query.split("&"))


def redact_key_query_param(url: str) -> str:
    before_fragment, hash_mark, fragment = url.partition("#")
    base, question_mark, query = before_fragment.partition("?")
    masked: Final = redact_key_query(query)
    if not question_mark or masked == query:
        return url
    return f"{base}?{masked}{hash_mark}{fragment}"


def redact_key_query_suffix(url: str, query: str) -> str:
    suffix: Final = f"?{query}"
    if query and url.endswith(suffix):
        return f"{redact_key_params_anywhere(url.removesuffix(suffix))}?{redact_key_query(query)}"
    return redact_key_params_anywhere(url)


def is_https_url_with_host(url: str) -> bool:
    try:
        parsed_url: Final = urlsplit(url)
        return parsed_url.scheme == "https" and bool(parsed_url.hostname)
    except ValueError:
        return False


def _normalized_host(host: str) -> str:
    return host.removeprefix("[").removesuffix("]").rstrip(".").lower()


def is_local_host(host: str) -> bool:
    return is_loopback_host(host) or _normalized_host(host).endswith(".localhost")


def is_loopback_host(host: str) -> bool:
    normalized: Final = _normalized_host(host)
    if normalized == "localhost":
        return True
    try:
        address: Final = ip_address(normalized)
    except ValueError:
        return False
    effective: Final = address.ipv4_mapped if isinstance(address, IPv6Address) and address.ipv4_mapped else address
    return effective.is_loopback or effective.is_unspecified


class BlockedAddressError(SSRFError):
    """Raised when a URL resolves to an address outbound requests may not reach."""


def encode_url_path_segment(value: object, *, field_name: str = "path parameter") -> str:
    """Percent-encode one user-controlled URL path segment.

    ``urllib.parse.quote(..., safe="")`` intentionally leaves RFC 3986
    unreserved characters such as ``.`` unescaped, so reject standalone dot
    segments before they can be appended to an upstream URL and normalized by
    the HTTP client.
    """
    if value is None:
        raise ValueError(f"{field_name} is required")

    value_str: Final = str(value)
    if value_str == "":
        raise ValueError(f"{field_name} is required")
    if value_str in {".", ".."}:
        raise ValueError(f"{field_name} cannot be a dot path segment")

    return quote(value_str, safe="")


def encode_url_path_segments(value: object, *, field_name: str = "path") -> str:
    """Percent-encode a user-controlled URL path made of multiple segments.

    Empty segments are rejected, so leading, trailing, or consecutive slashes
    fail closed instead of being normalized by the HTTP client.
    """
    if value is None:
        raise ValueError(f"{field_name} is required")

    value_str: Final = str(value)
    if value_str == "":
        raise ValueError(f"{field_name} is required")

    return "/".join(encode_url_path_segment(segment, field_name=field_name) for segment in value_str.split("/"))


def _strip_trailing_slashes_keeping_the_scheme(api_base: str) -> str:
    stripped: Final = api_base.rstrip("/")
    parts: Final = urlsplit(stripped)
    if parts.scheme and not (parts.netloc or parts.path or parts.query or parts.fragment):
        return api_base
    if not parts.query or not parts.path.endswith("/"):
        return stripped
    url_before_query, _, query = stripped.partition("?")
    return f"{url_before_query.rstrip('/')}?{query}"


def join_api_base(api_base: str, route: str) -> str:
    return f"{_strip_trailing_slashes_keeping_the_scheme(api_base)}/{route.lstrip('/')}"


def ensure_api_route(api_base: str, route: str) -> str:
    base: Final = _strip_trailing_slashes_keeping_the_scheme(api_base)
    if urlsplit(base).path.endswith(f"/{route.lstrip('/')}"):
        return base
    return join_api_base(base, route)


def _embedded_ipv4_or_self(ip: IPv6Address) -> IPv4Address | IPv6Address:
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip in _NAT64_WELL_KNOWN_PREFIX:
        return ip_address(ip.packed[-4:])
    return ip


def is_blocked_ip(addr: str) -> bool:
    """Return True for any IP not safe to reach from a user-supplied URL.

    Policy: default-deny via ``ip.is_global`` (RFC 6890), plus an explicit
    exception list for globally-routable cloud-fabric IPs that are still
    dangerous from inside a cloud VM (currently just Azure Wire Server).
    Unparseable addresses fail closed.
    """
    try:
        parsed: Final = ip_address(addr)
    except ValueError:
        return True  # fail-closed: unparseable addresses are blocked
    ip: Final = _embedded_ipv4_or_self(parsed) if isinstance(parsed, IPv6Address) else parsed
    if not ip.is_global or ip.is_multicast or ip.is_reserved:
        return True
    return any(ip in net for net in _CLOUD_METADATA_EXCEPTIONS)


def _normalize_host(host: str) -> str:
    """Lowercase and strip a trailing dot from a hostname."""
    return host.lower().rstrip(".")


def _default_port_for_scheme(scheme: str) -> int:
    return 443 if scheme == "https" else 80


def _parse_url_destination_allowlist_entry(
    entry: str,
) -> tuple[str, str | None, int | None] | None:
    """Parse an admin allowlist entry into host, optional scheme, optional port.

    Entries may be bare hosts (``api.example.com``), host+port
    (``api.example.com:8443``), or origins (``https://api.example.com``).
    URL paths are intentionally ignored so admins can paste an api_base value.
    """
    entry = entry.strip()
    if not entry:
        return None

    has_scheme: Final = "://" in entry
    parsed: Final = urlparse(entry if has_scheme else f"//{entry}")
    if has_scheme and parsed.scheme not in _ALLOWED_SCHEMES:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if not parsed.hostname:
        return None

    try:
        port = parsed.port
    except ValueError:
        return None

    scheme: Final[str | None] = parsed.scheme if has_scheme else None
    if scheme is not None and port is None:
        port = _default_port_for_scheme(scheme)

    return _normalize_host(parsed.hostname), scheme, port


def provider_url_destination_candidates(value: str) -> tuple[str, ...]:
    return tuple(
        candidate
        for part in value.split(",")
        for candidate in (part.strip(), part.strip().split("/", 1)[1] if "/" in part.strip() else "")
        if candidate
    )


def is_url_destination_allowed_by_host(url: str, allowed_hosts: list[str]) -> bool:
    """Return True when a credential-bearing provider URL is admin-allowlisted.

    This does not fetch, resolve, or rewrite URLs. It only answers whether the
    destination origin is explicitly trusted by configuration. Use ``safe_get``
    for user-controlled content fetches that require SSRF protection.
    """
    parsed: Final = urlparse(url)
    if parsed.scheme not in _ALLOWED_SCHEMES:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if not parsed.hostname:
        return False

    try:
        effective_port: Final = parsed.port or _default_port_for_scheme(parsed.scheme)
    except ValueError:
        return False

    normalized_host: Final = _normalize_host(parsed.hostname)
    configured_entries: Final = [allowed_hosts] if isinstance(allowed_hosts, str) else allowed_hosts
    for entry in configured_entries or []:
        if not isinstance(entry, str):
            continue
        parsed_entry = _parse_url_destination_allowlist_entry(entry)
        if parsed_entry is None:
            continue
        allowed_host, allowed_scheme, allowed_port = parsed_entry
        if allowed_host != normalized_host:
            continue
        if allowed_scheme is not None and allowed_scheme != parsed.scheme:
            continue
        if allowed_port is not None and allowed_port != effective_port:
            continue
        return True
    return False


def _format_host_header(hostname: str, port: int, default_port: int) -> str:
    """Build an RFC 7230 Host header value, bracketing IPv6 literals."""
    bracketed: Final = f"[{hostname}]" if ":" in hostname else hostname
    if port == default_port:
        return bracketed
    return f"{bracketed}:{port}"


def _sockaddr_host(sockaddr: _SockAddr, *, invalid_host: type[SSRFError] = OutboundDNSResolutionError) -> str:
    """Return the host element of a ``getaddrinfo`` sockaddr as ``str``.

    ``getaddrinfo`` with ``IPPROTO_TCP`` returns AF_INET / AF_INET6 sockaddrs
    whose first element is always a host string. mypy types it as
    ``str | int`` (since sockaddrs for other families can hold ints), so we
    narrow at the boundary. Fail closed if the stdlib ever returns something
    unexpected — a non-string here would mean we have no IP to check against
    the SSRF blocklist.
    """
    host: Final = sockaddr[0]
    if not isinstance(host, str):
        raise invalid_host(f"getaddrinfo returned non-string host: {host!r}")
    return host


def _is_host_allowlisted(hostname: str, effective_port: int) -> bool:
    """Check whether a host is in the admin-configured allowlist.

    Admin entries may be ``hostname`` (any port) or ``hostname:port``. IPv6
    literals are written bracketed (``[::1]`` / ``[::1]:8080``). Matching
    is case-insensitive on the hostname.
    """
    configured: Final[list[str]] = getattr(litellm, "user_url_allowed_hosts", []) or []
    if not configured:
        return False
    normalized_host: Final = _normalize_host(hostname)
    host_repr: Final = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
    candidates: Final[set[str]] = {host_repr, f"{host_repr}:{effective_port}"}
    allowlist: Final[set[str]] = {_normalize_host(entry) for entry in configured if entry}
    return bool(candidates & allowlist)


def _resolve_host(hostname: str, port: int) -> Sequence[tuple[int, int, int, str, _SockAddr]]:
    try:
        addrinfo: Final = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError) as exc:
        raise OutboundDNSResolutionError(f"DNS resolution failed for '{hostname}': {exc}") from exc

    if not addrinfo:
        raise OutboundDNSResolutionError(f"No addresses found for '{hostname}'")
    return addrinfo


def _checked_ip(sockaddr: _SockAddr, *, invalid_host: type[SSRFError], blocked_ip: type[SSRFError] = SSRFError) -> str:
    ip: Final = _sockaddr_host(sockaddr, invalid_host=invalid_host)
    if is_blocked_ip(ip):
        verbose_logger.debug("URL validation blocked resolved address %s", ip)
        raise blocked_ip(
            "URL targets a blocked address. "
            "If this is a legitimate internal service, add the host "
            "to `user_url_allowed_hosts` in general_settings."
        )
    return ip


def validate_url(url: str) -> tuple[str, str]:
    """
    Validate a user-supplied URL and rewrite it to connect to a validated IP.

    Resolves the hostname, checks all resolved IPs against blocked networks,
    then returns a rewritten URL that points to the validated IP along with
    the original hostname (for use in the Host header).

    This eliminates DNS rebinding because the caller connects to the IP we
    validated, not the hostname that could rebind. Callers should also disable
    follow_redirects to prevent redirect-based SSRF bypasses.

    Args:
        url: The user-supplied URL to validate.

    Returns:
        Tuple of (rewritten_url, host_header).
        The rewritten URL has the hostname replaced with the validated IP.
        The host_header value should be sent as the Host header.

    Raises:
        SSRFError: If the URL scheme is invalid or the hostname resolves
            to a private/internal IP address.
    """
    parsed: Final = urlparse(url)

    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise SSRFError(f"URL scheme '{parsed.scheme}' is not allowed")

    hostname: Final = parsed.hostname
    if not hostname:
        raise SSRFError("URL has no hostname")

    port: Final = parsed.port
    default_port: Final = _default_port_for_scheme(parsed.scheme)
    effective_port: Final = port if port is not None else default_port
    try:
        ascii_hostname = hostname.encode("idna").decode("ascii")  # rebind-ok: an internationalized name as punycode
    except UnicodeError:
        ascii_hostname = hostname  # rebind-ok: getaddrinfo reports a name idna cannot encode
    host_header: Final = _format_host_header(ascii_hostname, effective_port, default_port)

    is_allowlisted: Final = _is_host_allowlisted(hostname, effective_port)
    addrinfo: Final = _resolve_host(hostname, effective_port)
    if not is_allowlisted:
        for entry in addrinfo:
            _checked_ip(entry[4], invalid_host=OutboundDNSResolutionError, blocked_ip=BlockedAddressError)

    # For HTTPS with SSL verification enabled, TLS certificate validation
    # binds the connection to the hostname — DNS rebinding can't redirect
    # to a different server because the cert wouldn't match.
    # When SSL verification is disabled, this defense doesn't apply, so
    # we rewrite to the validated IP like HTTP.
    from litellm.secret_managers.main import str_to_bool

    env_ssl_verify: Final = os.getenv("SSL_VERIFY")
    ssl_verify: Final = env_ssl_verify if env_ssl_verify is not None else getattr(litellm, "ssl_verify", True)
    ssl_verify_disabled: Final = ssl_verify is False or (
        isinstance(ssl_verify, str) and not os.path.exists(ssl_verify) and str_to_bool(ssl_verify) is False
    )
    if parsed.scheme == "https" and not ssl_verify_disabled:
        return url, host_header

    # For HTTP, rewrite URL to connect to the validated IP directly
    # to prevent DNS rebinding (no TLS to bind the connection).
    # With force_ipv4 the proxy connects over IPv4 only, so pin an IPv4 address when the name has one
    pinned: Final = (
        next((entry for entry in addrinfo if entry[0] != socket.AF_INET6), addrinfo[0])
        if getattr(litellm, "force_ipv4", False)
        else addrinfo[0]
    )
    validated_ip: Final = _sockaddr_host(pinned[4])
    is_ipv6: Final = pinned[0] == socket.AF_INET6
    ip_host: Final = f"[{validated_ip}]" if is_ipv6 else validated_ip

    if port is not None:
        new_netloc = f"{ip_host}:{port}"
    else:
        new_netloc = ip_host

    rewritten: Final = urlunparse((parsed.scheme, new_netloc, parsed.path, parsed.params, parsed.query, ""))

    return rewritten, host_header


def validate_outbound_url(url: str) -> tuple[str, ...]:
    """Validate an outbound URL (such as a discovered OAuth endpoint) against SSRF.

    Enforces ``http``/``https`` scheme, non-empty hostname, no embedded userinfo,
    and rejects DNS results targeting non-global, multicast, reserved, cloud
    metadata, IPv4-mapped IPv6, or NAT64 addresses. Respects
    ``litellm.user_url_validation`` and ``litellm.user_url_allowed_hosts``.

    Returns the deduplicated tuple of validated resolved IP addresses in
    ``getaddrinfo`` order, or ``()`` when validation is skipped via
    ``user_url_validation=False`` or ``user_url_allowed_hosts``.
    """
    if not getattr(litellm, "user_url_validation", True):
        return ()

    try:
        parsed: Final = urlparse(url)
        port: Final = parsed.port
    except ValueError as exc:
        raise SSRFError(f"Invalid URL: {exc}") from exc

    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise SSRFError(f"URL scheme '{parsed.scheme}' is not allowed")

    if parsed.username is not None or parsed.password is not None:
        raise SSRFError("URL must not contain embedded credentials")

    hostname: Final = parsed.hostname
    if not hostname:
        raise SSRFError("URL has no hostname")

    effective_port: Final = port if port is not None else _default_port_for_scheme(parsed.scheme)
    if _is_host_allowlisted(hostname, effective_port):
        return ()

    addresses: Final = _resolve_host(hostname, effective_port)
    return tuple(dict.fromkeys(_checked_ip(entry[4], invalid_host=SSRFError) for entry in addresses))


async def async_validate_outbound_url(url: str) -> tuple[str, ...]:
    """Async wrapper around ``validate_outbound_url``."""
    if not getattr(litellm, "user_url_validation", True):
        return ()
    return await asyncio.to_thread(validate_outbound_url, url)


def assert_same_origin(candidate_url: str, expected_url: str) -> None:
    """Verify ``candidate_url`` shares scheme, host, and port with ``expected_url``.

    Use when an upstream API returns a URL meant for follow-up requests
    (e.g. an async-job polling URL that will be hit with the operator's
    API key in the headers). The upstream is trusted because the operator
    configured ``api_base``, but the URL it hands back must actually point
    back at the same origin or we'd be blindly forwarding credentials
    wherever the upstream told us to.

    Hostnames are compared case-insensitively. Default ports are made
    explicit (HTTP→80, HTTPS→443) so ``https://api.example.com:443/...``
    and ``https://api.example.com/...`` are treated as the same origin.

    Error messages identify *which* component mismatched but never echo
    the operator's ``expected`` host or the candidate's hostname back to
    the caller — in the SSRF threat model the caller is the attacker,
    and reflecting host info would be a secondary leak of operator
    infrastructure details.
    """
    candidate: Final = urlparse(candidate_url)
    expected: Final = urlparse(expected_url)

    if candidate.scheme not in _ALLOWED_SCHEMES:
        raise SSRFError("URL scheme is not allowed")

    if candidate.scheme != expected.scheme:
        raise SSRFError("Origin mismatch on scheme")

    candidate_host: Final = _normalize_host(candidate.hostname or "")
    expected_host: Final = _normalize_host(expected.hostname or "")
    if not candidate_host or candidate_host != expected_host:
        raise SSRFError("Origin mismatch on host")

    default_port: Final = 443 if candidate.scheme == "https" else 80
    candidate_port: Final = candidate.port if candidate.port is not None else default_port
    expected_port: Final = expected.port if expected.port is not None else default_port
    if candidate_port != expected_port:
        raise SSRFError("Origin mismatch on port")


_MAX_REDIRECTS: Final = 10


def _extract_redirect_url(response: httpx.Response, request_url: str) -> str:
    """Extract and resolve the redirect target from a response's Location header."""
    header_view: Final[_LocationHeaderView] = {"location": response.headers.get("location")}
    location: Final = header_view["location"]
    if not isinstance(location, str) or not location:
        raise SSRFError("Redirect response has no Location header")
    # Resolve relative URLs against the request URL
    return str(httpx.URL(request_url).join(location))


def _uses_https_proxy(client: object, target_url: str) -> bool:
    raw: Final = getattr(client, "client", client)
    if not isinstance(raw, (httpx.Client, httpx.AsyncClient)):
        return False
    # HTTPX exposes the per-origin mount selection only through this internal method.
    select_transport: Final[object] = getattr(raw, "_transport_for_url", None)
    if not callable(select_transport):
        return False
    transport: Final[object] = select_transport(httpx.URL(target_url))
    pool: Final = getattr(transport, "_pool", None)
    proxy_url: Final[object] = getattr(pool, "_proxy_url", None)
    return proxy_url is not None and getattr(proxy_url, "scheme", None) == b"https"


def sni_hop_options(
    client: object,
    original_url: str,
    validated_url: str,
    caller_extensions: Mapping[str, object] | None,
) -> tuple[Mapping[str, object] | None, bool]:
    original_hostname: Final = urlparse(original_url).hostname
    validated_parsed: Final = urlparse(validated_url)
    if original_hostname is None:
        return (dict(caller_extensions) if caller_extensions else None), False
    if (
        validated_parsed.scheme == "https"
        and validated_parsed.hostname != original_hostname
        and not _uses_https_proxy(client, validated_url)
    ):
        return {"sni_hostname": original_hostname, **(caller_extensions or {})}, True
    return (dict(caller_extensions) if caller_extensions else None), False


def hop_headers_for_request(
    base_headers: Mapping[str, str], original_host: str, *, close_connection: bool
) -> Mapping[str, str]:
    headers: Final = dict(base_headers)
    # A Host the caller configured wins, so the request never carries two Host lines
    if not any(k.lower() == "host" for k in headers):
        headers["Host"] = original_host
    if close_connection and not any(k.lower() == "connection" for k in headers):
        headers["Connection"] = "close"
    return headers


def safe_get(client: _UrlFetcher, url: str, **kwargs: Unpack[_FetchOptions]) -> httpx.Response:
    """
    Fetch a user-supplied URL with SSRF protection on every redirect hop.

    Validates the initial URL and each redirect target before making the
    request. No DNS rebinding (resolve-and-rewrite). No redirect bypass
    (each hop validated). No breaking change for legitimate CDN redirects.

    When ``litellm.user_url_validation`` is False, validation is bypassed
    and this function delegates to ``client.get(url, follow_redirects=True)``.

    Args:
        client: An httpx.Client (sync).
        url: The user-supplied URL.
        **kwargs: Additional kwargs passed to client.get().

    Returns:
        The final httpx.Response.
    """
    if not getattr(litellm, "user_url_validation", True):
        unvalidated_options: Final[_FetchOptions] = {
            **kwargs,
            "follow_redirects": kwargs.get("follow_redirects", True),
        }
        unvalidated: Final[_ResponseView] = {"response": client.get(url, **unvalidated_options)}
        return unvalidated["response"]
    fetcher_view: Final[_FetcherView] = {"fetcher": client}
    fetcher: Final = fetcher_view["fetcher"]
    caller_headers: Final = kwargs.get("headers", {})
    caller_extensions: Final = kwargs.get("extensions")
    for _ in range(_MAX_REDIRECTS):
        validated_url, original_host = validate_url(url)
        hop_extensions, sni_rewritten = pinned_sni_hop_options(fetcher, url, validated_url, caller_extensions)
        hop_options: _FetchOptions = {
            **kwargs,
            "headers": dict(hop_headers_for_request(caller_headers, original_host, close_connection=sni_rewritten)),
            "follow_redirects": False,
            "extensions": dict(hop_extensions) if hop_extensions is not None else None,
        }
        response = fetcher.get(validated_url, **hop_options)
        if not response.is_redirect:
            return response
        # Resolve the next hop against the ORIGINAL (pre-rewrite) URL so
        # relative Location headers keep the original hostname.
        url = _extract_redirect_url(response, url)
    raise SSRFError("Too many redirects")


async def async_safe_get(client: _AsyncUrlFetcher, url: str, **kwargs: Unpack[_AsyncFetchOptions]) -> httpx.Response:
    """Async version of safe_get."""
    if not getattr(litellm, "user_url_validation", True):
        unvalidated_options: Final[_AsyncFetchOptions] = {
            **kwargs,
            "follow_redirects": kwargs.get("follow_redirects", True),
        }
        unvalidated: Final[_ResponseView] = {"response": await client.get(url, **unvalidated_options)}
        return unvalidated["response"]
    fetcher_view: Final[_AsyncFetcherView] = {"fetcher": client}
    fetcher: Final = fetcher_view["fetcher"]
    caller_headers: Final = kwargs.get("headers", {})
    caller_extensions: Final = kwargs.get("extensions")
    for _ in range(_MAX_REDIRECTS):
        validated_url, original_host = await asyncio.to_thread(validate_url, url)
        hop_extensions, sni_rewritten = pinned_sni_hop_options(fetcher, url, validated_url, caller_extensions)
        hop_options: _AsyncFetchOptions = {
            **kwargs,
            "headers": dict(hop_headers_for_request(caller_headers, original_host, close_connection=sni_rewritten)),
            "follow_redirects": False,
            "extensions": dict(hop_extensions) if hop_extensions is not None else None,
        }
        response = await fetcher.get(validated_url, **hop_options)
        if not response.is_redirect:
            return response
        # Resolve the next hop against the ORIGINAL (pre-rewrite) URL so
        # relative Location headers keep the original hostname.
        url = _extract_redirect_url(response, url)
    raise SSRFError("Too many redirects")


_DEFAULT_PORTS: Final = MappingProxyType({"http": 80, "https": 443})


def _origin_of(url: str, *, allow_userinfo: bool = False) -> tuple[str, str, int] | None:
    try:
        parsed: Final = httpx.URL(url)
        host: Final = parsed.host
    except (httpx.InvalidURL, UnicodeError):
        return None
    if parsed.scheme not in _DEFAULT_PORTS or not host or parsed.port == 0:
        return None
    if not allow_userinfo and parsed.userinfo:
        return None
    return parsed.scheme, host, parsed.port if parsed.port is not None else _DEFAULT_PORTS[parsed.scheme]


_Origin: TypeAlias = tuple[str, str | None, int | None]


def has_http_origin(url: str) -> bool:
    return _origin_of(url) is not None


def origins_kept_by_redirect(url: str) -> frozenset[tuple[str, str, int]]:
    """Origins a redirect from ``url`` stays on: its own, or the HTTPS upgrade of an HTTP origin."""
    origin: Final = _origin_of(url, allow_userinfo=True)
    if origin is None:
        return frozenset()
    if origin[0] != "http":
        return frozenset({origin})
    return frozenset({origin, ("https", origin[1], 443 if origin[2] == 80 else origin[2])})


def redirect_keeps_origin(start_url: str, target_url: str) -> bool:
    return _origin_of(target_url, allow_userinfo=True) in origins_kept_by_redirect(start_url)


def is_configured_or_allowlisted_url(url: str, configured_urls: Collection[str]) -> bool:
    origin: Final = _origin_of(url, allow_userinfo=True)
    return origin is not None and (
        origin in {_origin_of(configured, allow_userinfo=True) for configured in configured_urls}
        or _is_host_allowlisted(origin[1], origin[2])
    )


async def async_get_configured_url(
    client: _AsyncUrlFetcher,
    url: str,
    **kwargs: Unpack[_AsyncFetchOptions],  # kwargs-ok: forward only the fetch options supplied by the caller
) -> httpx.Response:
    """GET an operator-configured URL as typed, following redirects on its own origin the same way.

    A redirect that leaves the configured origin continues through ``async_safe_get``.
    """
    if not getattr(litellm, "user_url_validation", True):
        configured: Final[_ResponseView] = {"response": await client.get(url, **kwargs)}
        return configured["response"]
    hop_options: Final[_AsyncFetchOptions] = {**kwargs, "follow_redirects": False}
    configured_origins: Final = origins_kept_by_redirect(url)
    current = url  # rebind-ok: each redirect advances the current hop
    for _ in range(_MAX_REDIRECTS):
        response = await client.get(current, **hop_options)
        if not response.is_redirect:
            return response
        current = _extract_redirect_url(response, current)
        if _origin_of(current, allow_userinfo=True) not in configured_origins:
            return await async_safe_get(client, current, **kwargs)
    raise SSRFError("Too many redirects")


def redirect_keeps_credentials(source: _Origin | None, target: _Origin | None) -> bool:
    """Only the same origin and a standard HTTP-to-HTTPS upgrade retain credentials."""
    if source is None or target is None:
        return False
    scheme, host, port = source
    return source == target or (scheme == "http" and port == 80 and target == ("https", host, 443))


_CROSS_HOST_HEADERS: Final = frozenset(
    {
        "accept",
        "accept-encoding",
        "connection",
        "content-encoding",
        "content-length",
        "content-type",
        "transfer-encoding",
        "user-agent",
    }
)


async def _checked_next_hop(
    client: httpx.AsyncClient, response: httpx.Response, request: httpx.Request
) -> httpx.Request | None:
    next_request: Final = response.next_request
    if next_request is None:
        return None
    try:
        await response.aread()
    finally:
        await response.aclose()
    if next_request.url.scheme not in _ALLOWED_SCHEMES:
        raise httpx.UnsupportedProtocol(
            f"Request URL has an unsupported protocol '{next_request.url.scheme}://'.", request=request
        )
    sent: Final = response.request
    named_origin: Final = f"{sent.url.scheme}://{sent.headers['host']}"
    same_origin: Final = (next_request.url.scheme, next_request.url.netloc) == (sent.url.scheme, sent.url.netloc)
    target: Final = named_origin + next_request.url.raw_path.decode() if same_origin else str(next_request.url)
    try:
        validated_url, host_header = await asyncio.to_thread(validate_url, target)
    except OutboundDNSResolutionError as e:
        raise httpx.ConnectError(str(e), request=request) from e
    carried: Final = dict[str, object](next_request.extensions)
    carried.pop("sni_hostname", None)
    hop_extensions, sni_rewritten = sni_hop_options(client, target, validated_url, carried)
    keeps_caller_headers: Final = same_origin or redirect_keeps_credentials(
        _origin_of(named_origin), _origin_of(target, allow_userinfo=True)
    )
    hop_headers: Final = (
        next_request.headers.copy()
        if keeps_caller_headers
        else httpx.Headers({k: v for k, v in next_request.headers.items() if k.lower() in _CROSS_HOST_HEADERS})
    )
    if keeps_caller_headers and "authorization" in sent.headers and "authorization" not in hop_headers:
        hop_headers["Authorization"] = sent.headers["authorization"]
    hop_headers["Host"] = host_header
    if sni_rewritten:
        hop_headers["Connection"] = "close"
    return httpx.Request(
        next_request.method,
        httpx.URL(validated_url).copy_with(userinfo=b""),
        headers=hop_headers,
        stream=next_request.stream,
        extensions=hop_extensions,
    )


async def async_safe_send(
    client: httpx.AsyncClient,
    request: httpx.Request,
    *,
    stream: bool = True,
) -> httpx.Response:
    """Send a prevalidated request, checking each redirect before forwarding it."""
    if not getattr(litellm, "user_url_validation", True):
        return await client.send(request, stream=stream)
    response = await client.send(request, stream=stream, follow_redirects=False, auth=None)  # rebind-ok: hop loop
    for _ in range(client.max_redirects):
        hop = await _checked_next_hop(client, response, request)
        if hop is None:
            return response
        response = await client.send(hop, stream=stream, follow_redirects=False, auth=None)
    if response.next_request is None:
        return response
    await response.aclose()
    raise httpx.TooManyRedirects("Exceeded maximum allowed redirects.", request=request)


def pinned_sni_hop_options(
    client: object, original_url: str, validated_url: str, caller_extensions: Mapping[str, object] | None
) -> tuple[Mapping[str, object] | None, bool]:
    hostname: Final = urlsplit(original_url).hostname
    destination: Final = urlsplit(validated_url)
    rewritten: Final = destination.scheme == "https" and hostname and hostname != destination.hostname
    if rewritten and not _uses_https_proxy(client, validated_url):
        return {**(caller_extensions or {}), "sni_hostname": hostname}, True
    return (dict(caller_extensions) if caller_extensions else None), False
