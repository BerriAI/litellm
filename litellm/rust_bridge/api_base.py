"""Which `api_base` values only Python's HTTP clients may read."""

from __future__ import annotations

from typing import Final
from urllib.parse import SplitResult, urlsplit


def is_unsendable_api_base(api_base: object) -> bool:
    """An api_base the native URL parser rejects or reads otherwise than httpx and aiohttp
    (no http(s) scheme, whitespace, control or non-ASCII characters, credentials, no host or a port
    Python cannot read): Python's client decides what such a URL does, from a relative-URL error to
    a request on the host it finds."""
    if not isinstance(api_base, str) or not api_base:
        return False
    return not (
        api_base.isascii()
        and api_base.isprintable()
        and " " not in api_base
        and api_base.lower().startswith(("http://", "https://"))
        and _plain_authority(api_base)
    )


def _plain_authority(api_base: str) -> bool:
    try:
        parts: Final = urlsplit(api_base)
    except ValueError:
        return True
    return bool(parts.hostname) and parts.username is None and _readable_port(parts)


def _readable_port(parts: SplitResult) -> bool:
    try:
        return parts.port is None or parts.port >= 0
    except ValueError:
        return False
