from __future__ import annotations

from typing import Final

try:
    import httpx as _third_party_httpx
except ImportError:
    _third_party_httpx = None  # rebind-ok: optional dependency sentinel

THIRD_PARTY_CONNECTION_ERROR_TYPES: Final[tuple[type[Exception], ...]] = (
    (
        _third_party_httpx.ConnectError,
        _third_party_httpx.ConnectTimeout,
        _third_party_httpx.ReadError,
        _third_party_httpx.ReadTimeout,
    )
    if _third_party_httpx is not None
    else ()
)
THIRD_PARTY_CONNECT_ERROR_TYPES: Final[tuple[type[Exception], ...]] = (
    (_third_party_httpx.ConnectError,) if _third_party_httpx is not None else ()
)
THIRD_PARTY_READ_TIMEOUT_TYPES: Final[tuple[type[Exception], ...]] = (
    (_third_party_httpx.ReadTimeout,) if _third_party_httpx is not None else ()
)
THIRD_PARTY_TRANSPORT_ERROR_TYPES: Final[tuple[type[Exception], ...]] = (
    (_third_party_httpx.TransportError,) if _third_party_httpx is not None else ()
)
THIRD_PARTY_HTTP_ERROR_TYPES: Final[tuple[type[Exception], ...]] = (
    (_third_party_httpx.HTTPError,) if _third_party_httpx is not None else ()
)
