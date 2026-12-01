from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm import BudgetExceededError
from litellm.proxy.spend_tracking.ai_tool_budget import AIToolBudgetStore, ai_tool_id
from litellm.proxy.utils import PrismaClient


@pytest.mark.parametrize(
    ("user_agent", "expected"),
    [
        ("claude-cli/2.1.0 (external, cli)", "claude-code"),
        ("claude-cli/2.1.0 (external, claude-desktop-3p)", "claude-desktop"),
        ("Cursor/1.0", "cursor"),
        ("GitHub-Copilot/1.0", "copilot"),
        ("GitHubCopilotChat/1.0", "copilot"),
        ("Codex/1.0", "codex"),
        ("codex_exec/1.0", "codex"),
        ("OpenCode/1.0", "opencode"),
        ("Google-Antigravity/1.0", "antigravity"),
        ("GeminiCLI/1.0", "gemini-cli"),
        ("Gemini-CLI/1.0", "gemini-cli"),
        ("Custom.Client/1.2 (extra)", "user-agent:custom.client"),
        (None, None),
    ],
)
def test_user_agent_matches_a_stable_budget_bucket(user_agent: str | None, expected: str | None) -> None:
    assert ai_tool_id(user_agent) == expected


@pytest.mark.asyncio
async def test_exhausted_tool_does_not_block_another_tool_or_member() -> None:
    async def lookup(query: str, team_id: str, user_id: str, tool_id: str) -> tuple[dict[str, object], ...]:
        if (team_id, user_id, tool_id) == ("team-1", "member-1", "claude-code"):
            return ({"tool_id": tool_id, "spend": 0.04, "max_budget": 0.04},)
        if tool_id == "cursor":
            return ({"tool_id": tool_id, "spend": 0.02, "max_budget": 0.04},)
        return ()

    prisma = MagicMock(spec=PrismaClient)
    prisma.writer_db.query_raw = AsyncMock(side_effect=lookup)
    store = AIToolBudgetStore(prisma)

    with pytest.raises(BudgetExceededError, match="Budget exceeded for AI tool Claude Code"):
        await store.check("team-1", "member-1", "claude-code/2.1")
    await store.check("team-1", "member-1", "Cursor/1.0")
    await store.check("team-1", "member-2", "claude-code/2.1")
    await store.check("team-2", "member-1", "claude-code/2.1")
