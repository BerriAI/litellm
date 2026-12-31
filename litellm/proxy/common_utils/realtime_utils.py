import json
from contextvars import ContextVar
from functools import lru_cache
from typing import Final

from litellm.constants import _REALTIME_BODY_CACHE_SIZE
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none

FIXED_MODEL_WEBSOCKET_SCOPE_KEY: Final = "litellm_fixed_model_websocket"
_NATIVE_WEBSOCKET_CONNECTION: Final[ContextVar[bool]] = ContextVar("litellm_native_websocket_connection", default=False)


def mark_native_websocket_connection() -> None:
    """Marks the rest of this connection's task as a native WebSocket, which is what makes its path an LLM route,
    so an operator's HTTP pass-through on the same path keeps the checks it had before."""
    _NATIVE_WEBSOCKET_CONNECTION.set(True)


def on_native_websocket_connection() -> bool:
    return _NATIVE_WEBSOCKET_CONNECTION.get()


NATIVE_WEBSOCKET_ROUTES: Final = frozenset({"/soniox"})


def is_native_websocket_route(route: str) -> bool:
    """Whether ``route`` is a native WebSocket path served on this very connection, the only place it is an LLM
    route, so an operator's HTTP pass-through on the same path keeps every check it had before."""
    return route in NATIVE_WEBSOCKET_ROUTES and on_native_websocket_connection()


def is_fixed_model_websocket(request: object) -> bool:
    scope: Final = as_str_mapping(attribute_or_none(request, "scope"))
    return scope is not None and scope.get(FIXED_MODEL_WEBSOCKET_SCOPE_KEY) is True


@lru_cache(maxsize=_REALTIME_BODY_CACHE_SIZE)
def realtime_request_body(model: str | None) -> bytes:
    """
    Generate the realtime websocket request body. Cached with LRU semantics to avoid repeated
    string formatting work while keeping memory usage bounded.
    """
    return json.dumps({"model": model}).encode()


_realtime_request_body: Final = realtime_request_body
