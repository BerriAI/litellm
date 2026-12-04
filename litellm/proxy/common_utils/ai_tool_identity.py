import re
from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping

SYSTEM_TAG_PREFIX: Final = "litellm:"
AI_TOOL_TAG_PREFIX: Final = f"{SYSTEM_TAG_PREFIX}ai-tool:"

_TOOL_PATTERNS: Final = (
    ("claude-desktop", r"^claude[-_ ]desktop\b|^claude-cli/\S+\s+\((?:[^)]*,\s*)?claude-desktop(?:-3p)?\s*[,)]"),
    ("claude-code", r"^(claude[-_ ]code|claude-user)\b|^claude-cli/\S+\s+\((?:[^)]*,\s*)?cli\s*[,)]"),
    ("codex", r"^codex(?:[ _/-]|$)"),
    ("cursor", r"^cursor\b"),
    ("copilot", r"^(github[-_ ]?copilot(?:[-_ ]?chat)?|copilot)\b"),
    ("opencode", r"^opencode\b"),
    ("antigravity", r"^(?:google[-_ ])?antigravity\b"),
    ("gemini-cli", r"^gemini[-_ ]?cli\b"),
)
_TOOLS: Final = tuple((tool, re.compile(pattern, re.IGNORECASE)) for tool, pattern in _TOOL_PATTERNS)
_PRODUCT: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}(?=[/\s]|$)")


def ai_tool_id(user_agent: str | None) -> str | None:
    if not user_agent:
        return None
    agent: Final = user_agent.strip()
    matched: Final = next((tool for tool, pattern in _TOOLS if pattern.search(agent)), None)
    if matched is not None:
        return matched
    product: Final = _PRODUCT.match(agent)
    return f"user-agent:{product[0].lower()}" if product is not None else None


def proxy_request_ai_tool(kwargs: Mapping[str, object]) -> str | None:
    params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
    request: Final = as_str_mapping(params.get("proxy_server_request")) or {}
    headers: Final = as_str_mapping(request.get("headers")) or {}
    user_agent: Final = headers.get("user-agent")
    return ai_tool_id(user_agent) if isinstance(user_agent, str) else None


def is_system_tag(value: object) -> bool:
    return isinstance(value, str) and value.startswith(SYSTEM_TAG_PREFIX)
