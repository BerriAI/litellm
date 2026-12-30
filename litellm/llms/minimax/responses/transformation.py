"""MiniMax native /v1/responses support.

MiniMax documents Codex against its OpenAI-compatible Responses API
(https://platform.minimax.cn/docs/m-plan/codex), so a Responses request should reach
https://api.minimax.cn/v1/responses untranslated. Without a responses config for this provider
LiteLLM bridges /v1/responses to /v1/chat/completions, which drops web_search tools, downgrades
custom tools to function tools, renames namespace tools, cannot round-trip
reasoning.encrypted_content, and turns text.format into response_format, which MiniMax's chat
endpoint rejects for JSON Schema union types.
"""

from typing import Final

from litellm.llms.openai_like.dynamic_config import create_responses_config_class
from litellm.llms.openai_like.json_loader import SimpleProviderConfig
from litellm.types.utils import LlmProviders

_MINIMAX_PROVIDER_SPEC: Final[dict[str, str]] = {  # mutable-ok: SimpleProviderConfig takes a plain dict
    "base_url": "https://api.minimax.io/v1",
    "api_key_env": "MINIMAX_API_KEY",
    "api_base_env": "MINIMAX_API_BASE",
}
_MINIMAX_PROVIDER: Final = SimpleProviderConfig(LlmProviders.MINIMAX.value, _MINIMAX_PROVIDER_SPEC)


class MinimaxResponsesAPIConfig(create_responses_config_class(_MINIMAX_PROVIDER)):
    pass
