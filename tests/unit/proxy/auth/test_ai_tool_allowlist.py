import pytest
from fastapi import HTTPException

from litellm.proxy.auth.ai_tool_allowlist import enforce_allowed_ai_tools


def test_missing_tool_is_allowed_when_no_level_restricts_it() -> None:
    assert enforce_allowed_ai_tools(None, key=[], team_member=[]) is None


def test_every_configured_level_must_allow_the_tool() -> None:
    with pytest.raises(HTTPException) as blocked:
        enforce_allowed_ai_tools("copilot", key=["copilot"], team=["claude-code"], team_member=["copilot"])
    assert blocked.value.status_code == 403
    assert blocked.value.detail == "AI tool 'copilot' is not allowed by the team allowlist."


def test_missing_tool_is_denied_by_a_nonempty_list() -> None:
    with pytest.raises(HTTPException) as blocked:
        enforce_allowed_ai_tools(None, user=["claude-code"])
    assert blocked.value.detail == "AI tool 'unknown' is not allowed by the user allowlist."
