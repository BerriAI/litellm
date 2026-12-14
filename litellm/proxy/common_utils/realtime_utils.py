import json
from functools import lru_cache
from typing import Final

from litellm.constants import _REALTIME_BODY_CACHE_SIZE
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none

FIXED_MODEL_WEBSOCKET_SCOPE_KEY: Final = "litellm_fixed_model_websocket"
WEBSOCKET_API_KEY_SUBPROTOCOL_PREFIX: Final = "openai-insecure-api-key."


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
