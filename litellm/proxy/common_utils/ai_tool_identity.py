import re
from typing import Final

from litellm.constants import SYSTEM_TAG_PREFIXES

AI_TOOL_TAG_PREFIX: Final = "LITELLM_AI_TOOL:"

_KNOWN_TOOLS: Final = tuple(
    (tool, re.compile(pattern, re.IGNORECASE))
    for tool, pattern in (
        ("claude-desktop", r"^claude[-_ ]desktop\b|^claude-cli/\S+\s+\((?:[^)]*,\s*)?claude-desktop(?:-3p)?\s*[,)]"),
        ("claude-code", r"^(claude[-_ ]code|claude-user)\b|^claude-cli/\S+\s+\((?:[^)]*,\s*)?cli\s*[,)]"),
        ("codex", r"^codex(?:[ _/-]|$)"),
        ("cursor", r"^cursor\b"),
        ("copilot", r"^(github[-_ ]?copilot(?:[-_ ]?chat)?|copilot)\b"),
        ("opencode", r"^opencode\b"),
        ("antigravity", r"^(?:google[-_ ])?antigravity\b"),
        ("gemini-cli", r"^gemini[-_ ]?cli\b"),
    )
)
_PRODUCT: Final = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]{0,127})(?:[/\s]|$)", re.ASCII)


def ai_tool_id(user_agent: str | None) -> str | None:
    agent: Final = (user_agent or "").strip()
    known: Final = next((tool for tool, pattern in _KNOWN_TOOLS if pattern.search(agent)), None)
    if known is not None:
        return known
    product: Final = _PRODUCT.match(agent)
    return f"user-agent:{product.group(1).lower()}" if product else None


def _tag_component(value: str) -> str:
    return value.replace("%", "%25").replace(":", "%3A")


def ai_tool_budget_tags(user_agent: str | None, team_id: str | None, user_id: str | None) -> tuple[str, ...]:
    tool: Final = ai_tool_id(user_agent)
    if tool is None or not team_id:
        return ()
    team_tag: Final = f"{AI_TOOL_TAG_PREFIX}{tool}:team:{_tag_component(team_id)}"
    return (team_tag, f"{team_tag}:user:{_tag_component(user_id)}") if user_id else (team_tag,)


def is_system_tag(value: object) -> bool:
    return isinstance(value, str) and value.startswith(SYSTEM_TAG_PREFIXES)
