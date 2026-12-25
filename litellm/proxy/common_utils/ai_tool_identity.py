import re
from typing import Final

from litellm.constants import SYSTEM_TAG_PREFIXES
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

AI_TOOL_TAG_PREFIX: Final = "LITELLM_AI_TOOL:"
USER_AGENT_TOOL_PREFIX: Final = "user-agent:"
BLOCKED_AI_TOOLS_METADATA_KEY: Final = "blocked_ai_tools"

_KNOWN_TOOLS: Final = tuple(
    (tool, re.compile(pattern, re.IGNORECASE))
    for tool, pattern in (
        ("claude-desktop", r"^claude[-_ ]desktop\b|^claude-cli/\S+\s+\((?:[^)]*,\s*)?claude-desktop(?:-3p)?\s*[,)]"),
        ("claude-code", r"^(claude[-_ ]code|claude-user)\b|^claude-cli/"),
        ("codex", r"^codex(?:[ _/-]|$)"),
        ("cursor", r"^cursor\b"),
        ("copilot", r"^(github[-_ ]?copilot(?:[-_ ]?chat)?|copilot)\b"),
        ("opencode", r"^opencode\b"),
        ("antigravity", r"^(?:google[-_ ])?antigravity\b"),
        ("gemini-cli", r"^gemini[-_ ]?cli\b"),
    )
)
KNOWN_AI_TOOL_IDS: Final = tuple(tool for tool, _ in _KNOWN_TOOLS)
_PRODUCT_TOKEN: Final = r"[a-z0-9][a-z0-9_.-]{0,127}"
_PRODUCT: Final = re.compile(rf"^({_PRODUCT_TOKEN})(?:[/\s]|$)", re.ASCII | re.IGNORECASE)
_LOWERCASE_PRODUCT: Final = re.compile(_PRODUCT_TOKEN, re.ASCII)


def ai_tool_ids(user_agent: str | None) -> tuple[str, ...]:
    agent: Final = (user_agent or "").strip()
    known: Final = next((tool for tool, pattern in _KNOWN_TOOLS if pattern.search(agent)), None)
    product: Final = _PRODUCT.match(agent)
    named: Final = (known, f"{USER_AGENT_TOOL_PREFIX}{product.group(1).lower()}" if product else None)
    return tuple(tool for tool in named if tool is not None)


def ai_tool_id(user_agent: str | None) -> str | None:
    return next(iter(ai_tool_ids(user_agent)), None)


def is_ai_tool_id(value: str) -> bool:
    return value in KNOWN_AI_TOOL_IDS or (
        value.startswith(USER_AGENT_TOOL_PREFIX)
        and _LOWERCASE_PRODUCT.fullmatch(value.removeprefix(USER_AGENT_TOOL_PREFIX)) is not None
    )


def blocked_ai_tools(metadata: object) -> tuple[str, ...]:
    fields: Final = as_str_mapping(metadata)
    stored: Final = as_object_list(fields.get(BLOCKED_AI_TOOLS_METADATA_KEY)) if fields is not None else None
    return tuple(entry for entry in stored or () if isinstance(entry, str))


def _tag_component(value: str) -> str:
    return value.replace("%", "%25").replace(":", "%3A")


def ai_tool_budget_tags(user_agent: str | None, team_id: str | None, user_id: str | None) -> tuple[str, ...]:
    tool: Final = ai_tool_id(user_agent)
    if tool is None or not team_id:
        return ()
    team_tag: Final = f"{AI_TOOL_TAG_PREFIX}{tool}:team:{_tag_component(team_id)}"
    return (team_tag, f"{team_tag}:user:{_tag_component(user_id)}") if user_id else (team_tag,)


def is_system_tag(value: object) -> bool:
    return isinstance(value, str) and value.replace("\x00", "").lstrip().startswith(SYSTEM_TAG_PREFIXES)
