import pytest

from litellm.proxy.common_utils.ai_tool_identity import ai_tool_id


@pytest.mark.parametrize(
    ("user_agent", "expected"),
    (
        ("claude-cli/2.0 (cli, external)", "claude-code"),
        (" CODEX/1.2 ", "codex"),
        ("cursor/1.2", "cursor"),
        ("GitHub-Copilot-Chat/1.2", "copilot"),
        ("opencode/1.2", "opencode"),
        ("google-antigravity/1.2", "antigravity"),
        ("GeminiCLI/1.2", "gemini-cli"),
        ("MyClient/2.0 (toolkit)", "user-agent:myclient"),
        (" -invalid-client/2.0", None),
        ("", None),
        (None, None),
    ),
)
def test_normalizes_known_ai_tools_and_falls_back_to_the_user_agent_product(
    user_agent: str | None, expected: str | None
) -> None:
    assert ai_tool_id(user_agent) == expected
