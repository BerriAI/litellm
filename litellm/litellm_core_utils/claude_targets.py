from collections.abc import Mapping
from typing import Final


def is_claude_tool_target(custom_llm_provider: str | None, model: str) -> bool:
    if custom_llm_provider == "anthropic":
        return True
    model_lower: Final = model.lower()
    if custom_llm_provider == "bedrock":
        return "claude" in model_lower or ("arn:" in model_lower and ":bedrock:" in model_lower)
    if custom_llm_provider == "azure_ai" or custom_llm_provider == "vertex_ai":
        return "claude" in model_lower
    return False


def is_claude_model_target(custom_llm_provider: str | None, model: str) -> bool:
    return "claude" in model.lower() and is_claude_tool_target(custom_llm_provider, model)


def is_anthropic_usage_object(usage_object: Mapping[str, object]) -> bool:
    if "prompt_tokens" in usage_object or "input_tokens" not in usage_object:
        return False
    return any(key in usage_object for key in ("cache_read_input_tokens", "cache_creation_input_tokens"))
