import re
from collections.abc import Mapping, MutableMapping, Sequence
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Final,
    Protocol,
    TypeVar,
    cast,  # noqa: TID251  # preserve the original request metadata mapping when removing reserved tags
)

from litellm.litellm_core_utils.safe_json_loads import safe_json_loads_value

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


AI_TOOL_TAG_PREFIX: Final = "ai-tool:"
_Tag = TypeVar("_Tag")
_TOOL_PATTERNS: Final = (
    ("claude-desktop", r"^claude[-_ ]desktop\b|^claude-cli/\S+\s+\((?:[^)]*,\s*)?claude-desktop-3p\s*[,)]"),
    ("claude-code", r"^(claude[-_ ]code|claude-user)\b|^claude-cli/\S+\s+\((?:[^)]*,\s*)?cli\s*[,)]"),
    ("cursor", r"^cursor\b"),
    ("copilot", r"^(github[-_ ]?copilot(?:[-_ ]?chat)?|copilot)\b"),
    ("codex", r"^codex(?:[ _/-]|$)"),
    ("opencode", r"^opencode\b"),
    ("antigravity", r"^(?:google[-_ ])?antigravity\b"),
    ("gemini-cli", r"^gemini[-_ ]?cli\b"),
)
_TOOLS: Final = tuple((tool, re.compile(pattern, re.IGNORECASE)) for tool, pattern in _TOOL_PATTERNS)


@lru_cache(maxsize=1024)
def _classify(user_agent: str) -> str | None:
    agent: Final = user_agent.strip()
    return next((tool for tool, pattern in _TOOLS if pattern.search(agent)), None)


def without_ai_tool_tags(tags: Sequence[_Tag]) -> tuple[_Tag, ...]:
    return tuple(tag for tag in tags if not (isinstance(tag, str) and tag.startswith(AI_TOOL_TAG_PREFIX)))


def _strip_tags(fields: MutableMapping[str, object]) -> bool:  # mutable-ok: remove reserved tags in place
    raw: Final = fields.get("tags")
    if not isinstance(raw, list):
        return False
    tags: Final = cast(Sequence[object], raw)  # cast-ok: list elements are read as objects
    clean: Final = without_ai_tool_tags(tags)
    if len(clean) == len(tags):
        return False
    fields["tags"] = list(clean)  # rebind-ok: replace caller tags with filtered tags
    return True


def _strip_metadata_tags(body: MutableMapping[str, object], slot: str) -> None:  # mutable-ok: update request metadata
    value: Final = body.get(slot)
    parsed: Final = safe_json_loads_value(value) if isinstance(value, str) else value
    if isinstance(parsed, dict):
        fields: Final = cast(MutableMapping[str, object], parsed)  # cast-ok: metadata uses string keys
        if _strip_tags(fields) and isinstance(value, str):
            body[slot] = fields  # rebind-ok: store sanitized JSON metadata


def strip_caller_body_tags(body: MutableMapping[str, object]) -> None:  # mutable-ok: sanitize the shared request
    _ = _strip_tags(body)
    for slot in ("metadata", "litellm_metadata"):
        _strip_metadata_tags(body, slot)


class _RequestHeaders(Protocol):
    @property
    def headers(self) -> Mapping[str, str]: ...


class AIToolTagResolver:
    @staticmethod
    def resolve(identity: "UserAPIKeyAuth", request: _RequestHeaders | None) -> tuple[str, ...]:
        metadata: Final[Mapping[str, object] | None] = identity.team_metadata
        enabled: Final = metadata.get("ai_tool_budgets") if metadata else None
        if not isinstance(enabled, list) or not enabled:
            return ()
        if not identity.team_id or request is None:
            return ()
        user_agent: Final = request.headers.get("user-agent")
        tool: Final = _classify(user_agent) if user_agent else None
        if tool is None or tool not in enabled:
            return ()
        team_tag: Final = f"{AI_TOOL_TAG_PREFIX}{tool}:team:{identity.team_id}"
        return (team_tag, f"{team_tag}:user:{identity.user_id}") if identity.user_id else (team_tag,)
