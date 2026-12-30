import hashlib
import hmac
import secrets
from collections.abc import Sequence
from typing import Final

from openai.types.responses.response_function_web_search import ResponseFunctionWebSearch
from pydantic import BaseModel

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.types.llms.gemini import GEMINI_SEARCH_TOOL_ID_PREFIX
from litellm.types.responses.main import build_web_search_call, web_search_call_tool_id

_SEARCH_CALL_ID_KEY: Final = secrets.token_bytes(32)
_SEARCH_CALL_KEYS: Final = frozenset(ResponseFunctionWebSearch.model_fields) | {
    "cache_control",
    "provider_specific_fields",
}


def _search_call_id(response_id: str, query: str) -> str:
    digest: Final = hmac.new(_SEARCH_CALL_ID_KEY, f"{response_id}\0{query}".encode(), hashlib.sha256).hexdigest()[:16]
    return f"{GEMINI_SEARCH_TOOL_ID_PREFIX}{response_id}_{digest}"


def gemini_web_search_calls(response_id: str, queries: Sequence[str]) -> tuple[ResponseFunctionWebSearch, ...]:
    return tuple(
        build_web_search_call(_search_call_id(response_id, query), {"query": query}, None, status="completed")
        for query in queries
    )


def is_gemini_web_search_call(item: object) -> bool:
    fields: Final = as_str_mapping(item.model_dump() if isinstance(item, BaseModel) else item)
    match fields:
        case {"type": "web_search_call", "id": str(call_id)} if fields.keys() <= _SEARCH_CALL_KEYS:
            tool_id: Final = web_search_call_tool_id(call_id)
            return tool_id is not None and tool_id.startswith(GEMINI_SEARCH_TOOL_ID_PREFIX)
        case _:
            return False


def without_gemini_web_search_calls(input: object) -> object:
    items: Final = as_object_list(input)
    if items is None:
        return input
    return [item for item in items if not is_gemini_web_search_call(item)]
