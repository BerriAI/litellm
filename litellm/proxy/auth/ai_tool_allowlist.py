from collections.abc import Sequence
from typing import Final

from fastapi import HTTPException, Request

COMPLETION_ADAPTER_MARKER: Final = "_litellm_completion_adapter"


def is_completion_adapter_request(request: Request) -> bool:
    return getattr(request.scope.get("endpoint"), COMPLETION_ADAPTER_MARKER, False) is True


def enforce_allowed_ai_tools(
    tool: str | None,
    *,
    key: Sequence[str] | None = None,
    user: Sequence[str] | None = None,
    team: Sequence[str] | None = None,
    team_member: Sequence[str] | None = None,
) -> None:
    label: Final = tool if tool is not None else "unknown"
    for level, allowed in (("key", key), ("user", user), ("team", team), ("team member", team_member)):
        if allowed and tool not in allowed:
            raise HTTPException(status_code=403, detail=f"AI tool '{label}' is not allowed by the {level} allowlist.")
