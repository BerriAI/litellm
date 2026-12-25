from typing import Final

import pytest

from litellm.proxy.common_utils.ai_tool_identity import (
    ai_tool_budget_tags,
    ai_tool_id,
    ai_tool_ids,
    is_ai_tool_id,
    is_system_tag,
)


@pytest.mark.parametrize(
    ("user_agent", "tool"),
    [
        ("claude-code/1.0", "claude-code"),
        ("claude-cli/2.1.0 (external, cli)", "claude-code"),
        ("claude-cli/2.1.0", "claude-code"),
        ("claude-cli/2.1.0 (external, sdk-ts)", "claude-code"),
        ("claude-cli/2.1.0 (external, claude-desktop)", "claude-desktop"),
        ("claude-cli/2.1.0 (claude-desktop-3p, x)", "claude-desktop"),
        ("codex_cli_rs/1.0", "codex"),
        ("codexium/1.0", "user-agent:codexium"),
        ("Cursor/1.0", "cursor"),
        ("GitHubCopilotChat/0.30", "copilot"),
        ("opencode/0.3", "opencode"),
        ("google-antigravity/1", "antigravity"),
        ("GeminiCLI/0.1", "gemini-cli"),
        ("  MyAgent/2.0 (linux)", "user-agent:myagent"),
        ("(compatible)", None),
        ("", None),
        (None, None),
    ],
)
def test_a_user_agent_names_its_ai_tool(user_agent: str | None, tool: str | None) -> None:
    assert ai_tool_id(user_agent) == tool


@pytest.mark.parametrize(
    "user_agent",
    [
        "claude-cli/2.1.0 (external, claude-desktop)",
        "claude-cli/2.1.0",
        "codex_cli_rs/1.0",
        "Cursor/1.0",
        "GitHubCopilotChat/0.30",
        "opencode/0.3",
        "google-antigravity/1",
        "GeminiCLI/0.1",
        "codexium/1.0",
        "  MyAgent/2.0 (linux)",
        "curl/8.7.1",
    ],
)
def test_every_tool_a_user_agent_names_is_an_ai_tool_id(user_agent: str) -> None:
    tools: Final = ai_tool_ids(user_agent)
    assert tools
    assert all(is_ai_tool_id(tool) for tool in tools)


@pytest.mark.parametrize(
    ("user_agent", "tools"),
    [
        ("Cursor/2.0", ("cursor", "user-agent:cursor")),
        ("claude-cli/2.1.0 (external, claude-desktop)", ("claude-desktop", "user-agent:claude-cli")),
        ("copilot!", ("copilot",)),
        ("curl/8.7.1", ("user-agent:curl",)),
        ("(compatible)", ()),
        (None, ()),
    ],
)
def test_a_user_agent_answers_to_its_known_id_and_its_product_id(
    user_agent: str | None, tools: tuple[str, ...]
) -> None:
    assert ai_tool_ids(user_agent) == tools


@pytest.mark.parametrize("value", ["user-agent:cursor", "user-agent:windsurf", "user-agent:my_agent.v2-beta"])
def test_a_product_id_stays_valid_whether_or_not_a_release_names_its_tool(value: str) -> None:
    assert is_ai_tool_id(value)


@pytest.mark.parametrize(
    "value",
    [
        "Copilot",
        "github-copilot",
        "user-agent:Curl",
        "user-agent:curl/8.7.1",
        "user-agent:-curl",
        "user-agent:",
        "curl",
        "",
    ],
)
def test_a_value_no_user_agent_can_name_is_not_an_ai_tool_id(value: str) -> None:
    assert not is_ai_tool_id(value)


@pytest.mark.parametrize(
    ("user_agent", "team_id", "user_id", "tags"),
    [
        (
            "claude-cli/2.1.0 (external, cli)",
            "platform",
            "alice",
            ("LITELLM_AI_TOOL:claude-code:team:platform", "LITELLM_AI_TOOL:claude-code:team:platform:user:alice"),
        ),
        ("Cursor/1.0", "platform", None, ("LITELLM_AI_TOOL:cursor:team:platform",)),
        ("Cursor/1.0", None, "alice", ()),
        ("(compatible)", "platform", "alice", ()),
    ],
)
def test_ai_tool_budget_tags_name_the_tool_team_and_member(
    user_agent: str, team_id: str | None, user_id: str | None, tags: tuple[str, ...]
) -> None:
    assert ai_tool_budget_tags(user_agent, team_id, user_id) == tags


@pytest.mark.parametrize(
    ("tag", "reserved"),
    [
        ("LITELLM_AI_TOOL:cursor:team:platform", True),
        ("LITELLM_AI_\x00TOOL:cursor:team:platform", True),
        ("\x00 LITELLM_AI_TOOL:cursor:team:platform", True),
        ("  LITELLM_AI_TOOL:cursor:team:platform", True),
        ("LITELLM_REGION_EU", False),
        ("litellm:ai-tool:cursor", True),
        ("litellm_team", False),
        ("my-LITELLM_tag", False),
        (7, False),
    ],
)
def test_only_litellm_prefixed_tags_are_reserved(tag: object, reserved: bool) -> None:
    assert is_system_tag(tag) is reserved


def test_ai_tool_budget_tags_cannot_collide_across_teams_through_separators_in_ids() -> None:
    member_tag: Final = ai_tool_budget_tags("Cursor/1.0", "platform", "alice")[1]
    spoofing_team_tags: Final = ai_tool_budget_tags("Cursor/1.0", "platform:user:alice", None)
    encoded_lookalike_tags: Final = ai_tool_budget_tags("Cursor/1.0", "platform%3Auser%3Aalice", None)

    assert member_tag == "LITELLM_AI_TOOL:cursor:team:platform:user:alice"
    assert spoofing_team_tags == ("LITELLM_AI_TOOL:cursor:team:platform%3Auser%3Aalice",)
    assert len({member_tag, *spoofing_team_tags, *encoded_lookalike_tags}) == 3
