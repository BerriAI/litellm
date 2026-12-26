"""Builds the request that goes to a service from the one a session sent, before any key is on it."""

from dataclasses import dataclass
from typing import Final
from urllib.parse import urlsplit

from fastapi import Request

from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.services.approvals import NOBODY_TO_ASK
from litellm.proxy.services.catalog import Service
from litellm.proxy.services.paths import ServicePath, approval_needed, request_allowed, service_path
from litellm.proxy.services.placement import RawHeaders, clean_query, clean_request_headers
from litellm.types.proxy.services import SERVICE_HOST_HEADER, ServiceDefinition

MAX_BODY_BYTES: Final = 16 * 1024 * 1024

_NOT_ALLOWED: Final = SessionRefusal("request_not_allowed", "This service does not allow this method and path")
_NO_SUCH_HOST: Final = SessionRefusal(
    "request_not_allowed", f"{SERVICE_HOST_HEADER} names a host this service doesn't have"
)
_TOO_LARGE: Final = SessionRefusal("body_too_large", "The body is over 16 MiB")


@dataclass(frozen=True, slots=True)
class RelayedCall:
    """One request on its way out, before any key is on it."""

    service: Service
    method: str
    url: str
    headers: RawHeaders
    query: str
    body: bytes
    needs_approval: bool


def requested_path(request: Request, service: str) -> ServicePath | SessionRefusal:
    raw_path: Final[object] = request.scope.get("raw_path")
    if not isinstance(raw_path, bytes):
        return SessionRefusal("invalid_path", "This server does not say how the path was written")
    root_path: Final[object] = request.scope.get("root_path")
    return service_path(raw_path.partition(b"?")[0], root_path if isinstance(root_path, str) else "", service)


async def outgoing_call(
    request: Request, service: Service, path: ServicePath, *, for_a_person: bool, key_header: str | None
) -> RelayedCall | SessionRefusal:
    definition: Final = service.definition
    if not request_allowed(definition.allow, request.method, path):
        return _NOT_ALLOWED
    needs_approval: Final = approval_needed(definition.allow, request.method, path)
    if needs_approval and not for_a_person:
        return NOBODY_TO_ASK
    origin: Final = _origin(definition, request.headers.get(SERVICE_HOST_HEADER))
    if origin is None:
        return _NO_SUCH_HOST
    body: Final = await _read_body(request)
    if body is None:
        return _TOO_LARGE
    return RelayedCall(
        service=service,
        method=request.method,
        url=f"{origin}{path.raw}",
        headers=clean_request_headers(request.headers.raw, definition, key_header),
        query=clean_query(request.url.query, definition),
        body=body,
        needs_approval=needs_approval,
    )


async def _read_body(request: Request) -> bytes | None:
    """The body byte for byte, or ``None`` when it is over the limit."""
    declared: Final = request.headers.get("content-length", "")
    if declared.isdecimal() and int(declared) > MAX_BODY_BYTES:
        return None
    body: Final = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            return None
        body.extend(chunk)
    return bytes(body)


def _origin(service: ServiceDefinition, host: str | None) -> str | None:
    """The service's own address, or one of its other hosts, which have no base path."""
    if host is None:
        return service.url
    return f"{urlsplit(service.url).scheme}://{host.lower()}" if host.lower() in service.extra_hosts else None
