from collections.abc import Mapping
from typing import Final

import pytest
from starlette.requests import Request

from litellm.proxy.auth.ai_tool_tag_resolver import AIToolTagResolver, strip_caller_body_tags
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


class _UnreadableHeaders:
    @property
    def headers(self) -> Mapping[str, str]:
        raise AssertionError("Teams that did not opt in must not read request headers")


@pytest.mark.parametrize("metadata", [None, {}, {"ai_tool_budgets": []}, {"ai_tool_budgets": "codex"}])
def test_non_opted_in_teams_do_not_read_headers(metadata: dict[str, object] | None) -> None:
    identity = UserAPIKeyAuth(team_id="team", team_metadata=metadata)
    assert AIToolTagResolver.resolve(identity, _UnreadableHeaders()) == ()


@pytest.mark.parametrize(
    ("user_agent", "tool"),
    [
        ("claude-cli/2.0 (cli, external)", "claude-code"),
        ("claude-cli/2.0 (external, claude-desktop-3p, agent)", "claude-desktop"),
        (" CODEX/1.2 ", "codex"),
        ("cursor/1.2", "cursor"),
        ("GitHub-Copilot-Chat/1.2", "copilot"),
        ("opencode/1.2", "opencode"),
        ("google-antigravity/1.2", "antigravity"),
        ("GeminiCLI/1.2", "gemini-cli"),
        ("python/gevent-http-client", None),
        ("", None),
    ],
)
def test_tool_tags_use_known_user_agent_and_authenticated_scope(user_agent: str, tool: str | None) -> None:
    identity = UserAPIKeyAuth(
        team_id="team", user_id="member", team_metadata={"ai_tool_budgets": [tool] if tool else ["codex"]}
    )
    request = Request({"type": "http", "headers": [(b"user-agent", user_agent.encode())]})
    actual = AIToolTagResolver.resolve(identity, request)
    assert actual == (() if tool is None else (f"ai-tool:{tool}:team:team", f"ai-tool:{tool}:team:team:user:member"))


@pytest.mark.parametrize(("user_agent", "expected"), [(b"codex/1.2", ("ai-tool:codex:team:team",)), (b"cursor", ())])
def test_team_only_key_gets_only_the_enabled_team_tag(user_agent: bytes, expected: tuple[str, ...]) -> None:
    identity = UserAPIKeyAuth(team_id="team", team_metadata={"ai_tool_budgets": ["codex"]})
    request = Request({"type": "http", "headers": [(b"user-agent", user_agent)]})
    assert AIToolTagResolver.resolve(identity, request) == expected


def test_reserved_tags_are_removed_from_all_caller_body_slots() -> None:
    spoof: Final = "ai-tool:codex:team:someone-else"
    body: Final[dict[str, object]] = {
        "tags": ["root", spoof],
        "metadata": {"tags": [spoof, "caller"], "session_id": "session"},
        "litellm_metadata": '{"tags":["ai-tool:cursor:team:elsewhere","other"]}',
    }
    strip_caller_body_tags(body)
    assert body == {
        "tags": ["root"],
        "metadata": {"tags": ["caller"], "session_id": "session"},
        "litellm_metadata": {"tags": ["other"]},
    }
