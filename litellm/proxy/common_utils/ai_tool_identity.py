from collections.abc import Mapping
from typing import Final

from litellm.constants import SYSTEM_TAG_PREFIX
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.rust_bridge._rust import budget_scope_ai_tool_id

AI_TOOL_TAG_PREFIX: Final = f"{SYSTEM_TAG_PREFIX}ai-tool:"


def ai_tool_id(user_agent: str | None) -> str | None:
    return budget_scope_ai_tool_id(user_agent) if user_agent else None


def proxy_request_ai_tool(kwargs: Mapping[str, object]) -> str | None:
    params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
    request: Final = as_str_mapping(params.get("proxy_server_request")) or {}
    headers: Final = as_str_mapping(request.get("headers")) or {}
    user_agent: Final = headers.get("user-agent")
    return ai_tool_id(user_agent) if isinstance(user_agent, str) else None


def is_system_tag(value: object) -> bool:
    return isinstance(value, str) and value.startswith(SYSTEM_TAG_PREFIX)
