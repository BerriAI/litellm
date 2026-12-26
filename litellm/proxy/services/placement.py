"""Puts a service's key on a request and takes everything that could be a key off it first."""

import base64
import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Final, TypeAlias
from urllib.parse import quote, unquote_plus

from litellm.types.proxy.agent_sessions import AGENT_SESSION_TOKEN_PREFIX
from litellm.types.proxy.auth.special_headers import SpecialHeaders
from litellm.types.proxy.services import (
    BasicPlacement,
    HeaderPlacement,
    Placement,
    QueryPlacement,
    ServiceDefinition,
    placement_target,
)

RawHeaders: TypeAlias = Sequence[tuple[bytes, bytes]]

_SESSION_TOKEN: Final = re.compile(f"{AGENT_SESSION_TOKEN_PREFIX}[A-Za-z0-9_-]*")

_HOP_BY_HOP: Final = frozenset(
    ("connection", "keep-alive", "te", "trailer", "trailers", "transfer-encoding", "upgrade", "expect")
)
_METHOD_OVERRIDES: Final = frozenset(("x-http-method-override", "x-http-method", "x-method-override"))
_REWRITTEN: Final = frozenset(("host", "content-length", "accept-encoding"))
_ABOUT_THE_CALLER: Final = frozenset(("cookie", "forwarded", "via", "x-real-ip"))
_DROPPED: Final = (
    _HOP_BY_HOP | _METHOD_OVERRIDES | _REWRITTEN | _ABOUT_THE_CALLER | SpecialHeaders.litellm_credential_header_names()
)
_DROPPED_PREFIXES: Final = ("proxy-", "x-litellm-", "x-forwarded-")
_DROPPED_FROM_REPLY: Final = _HOP_BY_HOP | frozenset(("set-cookie", "set-cookie2", "proxy-authenticate"))


@dataclass(frozen=True, slots=True)
class PlacedKeys:
    headers: RawHeaders
    query: str
    secrets: tuple[str, ...]


def _basic(placement: BasicPlacement, secret: str) -> str:
    if placement.username is not None:
        return f"{placement.username}:{secret}"
    return secret if ":" in secret else f"{secret}:"


def _header(placement: Placement, secret: str) -> tuple[str, str] | None:
    match placement:
        case HeaderPlacement(name=name, prefix=prefix):
            return name, f"{prefix} {secret}" if prefix else secret
        case BasicPlacement():
            return "Authorization", f"Basic {base64.b64encode(_basic(placement, secret).encode()).decode()}"
        case QueryPlacement():
            return None


def _secret_forms(placement: Placement, secret: str) -> tuple[str, ...]:
    if not isinstance(placement, BasicPlacement):
        return (secret,)
    login: Final = _basic(placement, secret)
    return secret, login, *(part for part in (secret.partition(":")[2],) if part)


def place_keys(keys: Sequence[tuple[Placement, str]]) -> PlacedKeys:
    """``keys`` pairs each place with its secret."""
    headers: Final = tuple(header for placement, secret in keys if (header := _header(placement, secret)) is not None)
    return PlacedKeys(
        headers=tuple((name.encode(), value.encode()) for name, value in headers),
        query="&".join(
            f"{quote(placement.name, safe='')}={quote(secret, safe='')}"
            for placement, secret in keys
            if isinstance(placement, QueryPlacement)
        ),
        secrets=tuple(chain.from_iterable(_secret_forms(placement, secret) for placement, secret in keys)),
    )


def _named_by_connection(headers: RawHeaders) -> frozenset[str]:
    listed: Final = b",".join(value for name, value in headers if name.lower() == b"connection")
    return frozenset(name.strip().lower() for name in listed.decode("latin-1").split(","))


def _targets(service: ServiceDefinition, kind: str) -> frozenset[str]:
    return frozenset(name for place, name in map(placement_target, service.auth) if place == kind)


def clean_request_headers(headers: RawHeaders, service: ServiceDefinition, key_header: str | None) -> RawHeaders:
    """The caller's headers without any login, routing, or method override of theirs."""
    dropped: Final = (
        _DROPPED
        | _named_by_connection(headers)
        | _targets(service, "header")
        | frozenset((key_header.lower(),) if key_header else ())
    )
    return tuple(
        (name, value)
        for name, value in headers
        if (lowered := name.decode("latin-1").lower()) not in dropped
        and not lowered.startswith(_DROPPED_PREFIXES)
        and AGENT_SESSION_TOKEN_PREFIX.encode() not in value
    )


def clean_query(query: str, service: ServiceDefinition) -> str:
    """The caller's query byte for byte, without a parameter that holds a key's place or a session token."""
    names: Final = _targets(service, "query")

    def kept(parameter: str) -> bool:
        plain: Final = unquote_plus(parameter)
        return plain.partition("=")[0].lower() not in names and AGENT_SESSION_TOKEN_PREFIX not in plain

    return "&".join(filter(kept, query.split("&"))) if query else ""


def clean_reply_headers(headers: Iterable[tuple[bytes, bytes]], *, also: Collection[str] = ()) -> RawHeaders:
    seen: Final = tuple(headers)
    dropped: Final = _DROPPED_FROM_REPLY | _named_by_connection(seen) | frozenset(also)
    return tuple(
        (name, value)
        for name, value in seen
        if (lowered := name.decode("latin-1").lower()) not in dropped and not lowered.startswith("x-litellm-")
    )


def hide_session_tokens(text: str) -> str:
    return _SESSION_TOKEN.sub("***", text)
