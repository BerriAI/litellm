import re
from typing import Final

_TOOL_PATTERNS: Final = (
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
