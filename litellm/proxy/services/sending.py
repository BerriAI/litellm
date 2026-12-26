"""Sends a request to a service with LiteLLM's key on it, and gives the answer back without the key."""

import logging
from collections.abc import AsyncIterator
from contextvars import ContextVar
from typing import Final

import httpx
from fastapi.responses import StreamingResponse
from starlette.responses import Response

from litellm.proxy.agent_sessions.errors import ANSWERED_BY_HEADER, SessionRefusal
from litellm.proxy.services.masking import KeyMask
from litellm.proxy.services.outgoing import RelayedCall
from litellm.proxy.services.placement import PlacedKeys, RawHeaders, clean_reply_headers

_TIMEOUT: Final = httpx.Timeout(connect=10.0, read=300.0, write=60.0, pool=10.0)
_READABLE_ENCODINGS: Final = frozenset(("gzip", "deflate"))
_UNREADABLE: Final = SessionRefusal("api_unreachable", "The API answered in an encoding LiteLLM can't check")

_RELAYING: Final = ContextVar("relaying_a_service_call", default=False)


def _not_relaying(_: logging.LogRecord) -> bool:
    """The whole URL of a request is logged by httpx, and a service's key can be in its query."""
    return not _RELAYING.get()


logging.getLogger("httpx").addFilter(_not_relaying)


async def send_call(client: httpx.AsyncClient, call: RelayedCall, keys: PlacedKeys) -> Response | SessionRefusal:
    query: Final = "&".join(filter(None, (call.query, keys.query)))
    outgoing: Final = httpx.Request(
        call.method,
        f"{call.url}?{query}" if query else call.url,
        headers=[*call.headers, (b"accept-encoding", b"identity"), *keys.headers],
        content=call.body or None,
        extensions={"timeout": _TIMEOUT.as_dict()},
    )
    relaying: Final = _RELAYING.set(True)
    try:
        answer: Final = await client.send(outgoing, stream=True, follow_redirects=False)
    except httpx.TimeoutException:
        return SessionRefusal("api_timeout", f"{call.service.definition.name} did not answer in time")
    except httpx.HTTPError:
        return SessionRefusal("api_unreachable", f"LiteLLM could not reach {call.service.definition.name}")
    finally:
        _RELAYING.reset(relaying)
    encoding: Final = _content_encoding(answer.headers.raw)
    if encoding != "identity" and encoding not in _READABLE_ENCODINGS:
        await answer.aclose()
        return _UNREADABLE
    mask: Final = KeyMask(keys.secrets)
    decoded: Final = encoding != "identity"
    headers: Final = clean_reply_headers(
        answer.headers.raw, also=("content-encoding", "content-length") if decoded else ()
    )
    reply: Final = StreamingResponse(_blanked(answer, mask, decoded=decoded), status_code=answer.status_code)
    reply.raw_headers = [
        *((name, mask.blank(value)) for name, value in headers),
        (ANSWERED_BY_HEADER.encode(), call.service.definition.name.encode()),
    ]
    return reply


def _content_encoding(headers: RawHeaders) -> str:
    named: Final = (value for name, value in headers if name.lower() == b"content-encoding")
    return b",".join(named).decode("latin-1").strip().lower() or "identity"


async def _blanked(answer: httpx.Response, mask: KeyMask, *, decoded: bool) -> AsyncIterator[bytes]:
    held = b""  # rebind-ok: the end of the last chunk, kept while it may be the start of the key
    try:
        async for chunk in answer.aiter_bytes() if decoded else answer.aiter_raw():
            ready, held = mask.split(held + chunk)
            if ready:
                yield ready
        if held:
            yield mask.blank(held)
    finally:
        await answer.aclose()
