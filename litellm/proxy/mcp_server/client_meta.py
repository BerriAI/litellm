"""Opt-in forwarding of the client's ``params._meta`` to an upstream MCP server.

By default the gateway sends the upstream only its own ``_meta`` (a progress token on
the legacy handshake; the 2026-07-28 envelope stamped by the client session). A server
with ``forward_client_meta: true`` also receives the client's custom keys, which servers
use for correlation and capability hints (for example ``openai/session`` or
``openai/userLocation`` from ChatGPT). See BerriAI/litellm#51171.

Keys the protocol or the gateway own are never forwarded:

- ``progressToken``: the gateway relays progress through its own token.
- ``traceparent`` / ``tracestate`` / ``baggage``: the gateway's own trace context.
- ``io.modelcontextprotocol/*``: the protocol envelope of the gateway's own upstream
  connection (version, client info, capabilities, log level, ...).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from mcp.types import RequestParamsMeta
from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_logger

if TYPE_CHECKING:
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

RESERVED_KEYS: Final = frozenset({"progressToken", "traceparent", "tracestate", "baggage"})
RESERVED_PREFIX: Final = "io.modelcontextprotocol/"
MAX_FORWARDED_META_BYTES: Final = 16 * 1024
_CLIENT_META: Final = TypeAdapter(Mapping[str, object])
_UPSTREAM_META: Final = TypeAdapter(RequestParamsMeta)


def _request_meta(request_ctx: object) -> Mapping[str, object] | None:
    try:
        return _CLIENT_META.validate_python(getattr(request_ctx, "meta", None))
    except ValidationError:
        return None


def client_meta_for_upstream(server: MCPServer, request_ctx: object) -> RequestParamsMeta | None:
    """The client's forwardable ``_meta`` keys for ``server``, or ``None``.

    ``None`` when the server has not opted in, there is no active MCP request, or
    nothing forwardable remains. An oversized result is dropped as a whole (never
    truncated) so the upstream never sees a partial object.
    """
    if not getattr(server, "forward_client_meta", False):
        return None
    meta: Final = _request_meta(request_ctx)
    if not meta:
        return None
    forwarded: Final = {
        key: value
        for key, value in meta.items()
        if key not in RESERVED_KEYS and not key.startswith(RESERVED_PREFIX) and key != "progress_token"
    }
    if not forwarded:
        return None
    try:
        size: Final = len(json.dumps(forwarded, default=str).encode())
    except (TypeError, ValueError):
        verbose_logger.warning("MCP: client _meta for %s is not JSON-serialisable; not forwarded", server.name)
        return None
    if size > MAX_FORWARDED_META_BYTES:
        verbose_logger.warning(
            "MCP: client _meta for %s is %s bytes (limit %s); not forwarded",
            server.name,
            size,
            MAX_FORWARDED_META_BYTES,
        )
        return None
    return _UPSTREAM_META.validate_python(forwarded)
