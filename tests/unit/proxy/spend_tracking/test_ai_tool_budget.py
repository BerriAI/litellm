from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from litellm import BudgetExceededError
from litellm.caching.dual_cache import DualCache
from litellm.proxy.management_endpoints.team_endpoints import AIToolBudgetUpdate
from litellm.proxy.spend_tracking.ai_tool_budget import (
    AIToolBudget,
    AIToolBudgetRow,
    AIToolBudgetStore,
    ai_tool_budget_alert_state,
    ai_tool_id,
    alert_ai_tool_budget,
)
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.types.integrations.slack_alerting import AlertType


@pytest.mark.parametrize(
    "budget",
    [AIToolBudget(tool_id="cursor", spend=0.5, max_budget=1.0), AIToolBudgetUpdate(tool_id="cursor", max_budget=1.0)],
)
def test_validated_ai_tool_budgets_cannot_be_mutated(budget: AIToolBudget | AIToolBudgetUpdate) -> None:
    with pytest.raises(ValidationError, match="Instance is frozen"):
        setattr(budget, "max_budget", -1.0)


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
    async def lookup(query: str, team_id: str, *ids: str) -> tuple[dict[str, object], ...]:
        if len(ids) == 1:
            return ()
        user_id, tool_id = ids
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


@pytest.mark.parametrize("user_id", ["member-1", "member-2", None])
@pytest.mark.asyncio
async def test_team_tool_limit_blocks_shared_spend_without_requiring_a_member(user_id: str | None) -> None:
    async def lookup(query: str, team_id: str, *ids: str) -> tuple[dict[str, object], ...]:
        if team_id == "team-1" and ids == ("claude-code",):
            return ({"tool_id": "claude-code", "spend": 0.04, "max_budget": 0.04},)
        return ()

    prisma = MagicMock(spec=PrismaClient)
    prisma.writer_db.query_raw = AsyncMock(side_effect=lookup)
    store = AIToolBudgetStore(prisma)
    with pytest.raises(BudgetExceededError, match="^Budget exceeded for AI tool Claude Code for team$"):
        await store.check("team-1", user_id, "claude-code/2.1")
    await store.check("team-1", user_id, "Cursor/1.0")
    await store.check("team-2", user_id, "claude-code/2.1")


@pytest.mark.asyncio
async def test_tool_default_limits_each_member_unless_the_member_has_an_override() -> None:
    async def lookup(query: str, team_id: str, *ids: str) -> tuple[dict[str, object], ...]:
        if ids == ("cursor",):
            return ({"tool_id": "cursor", "spend": 4.0, "max_budget": None, "default_member_max_budget": 1.0},)
        if ids[0] == "outsider":
            return ()
        return ({"tool_id": "cursor", "spend": 1.0, "max_budget": 2.0 if ids[0] == "override" else None},)

    prisma = MagicMock(spec=PrismaClient)
    prisma.writer_db.query_raw = AsyncMock(side_effect=lookup)
    store = AIToolBudgetStore(prisma)

    with pytest.raises(BudgetExceededError, match="Budget exceeded for AI tool Cursor"):
        await store.check("team-1", "inherits", "Cursor/1.0")
    await store.check("team-1", "override", "Cursor/1.0")
    await store.check("team-1", "outsider", "Cursor/1.0")


def test_recurring_tool_budget_ignores_spend_from_a_closed_period() -> None:
    reset_at = datetime(2026, 12, 2, tzinfo=timezone.utc)
    row = AIToolBudgetRow(
        tool_id="cursor", spend=10, max_budget=1, budget_duration="1d", window_spend=1, window_end=reset_at
    )
    before = row.for_period(datetime(2026, 12, 1, 16, tzinfo=timezone.utc))
    after = row.for_period(reset_at)
    assert (before.spend, before.budget_reset_at) == (1, reset_at)
    assert (after.spend, after.budget_reset_at) == (0, datetime(2026, 12, 3, tzinfo=timezone.utc))


@pytest.mark.parametrize(
    ("spend", "expected"),
    [(7.99, None), (8.0, "threshold_crossed"), (10.0, "budget_crossed"), (12.0, "budget_crossed")],
)
def test_tool_budget_alert_thresholds(spend: float, expected: str | None) -> None:
    assert ai_tool_budget_alert_state(spend, 10.0) == expected


@pytest.mark.asyncio
async def test_tool_budget_alerts_send_each_threshold_once_per_member_and_period() -> None:
    logging = MagicMock(spec=ProxyLogging)
    logging.internal_usage_cache = MagicMock()
    logging.slack_alerting_instance = MagicMock()
    logging.internal_usage_cache.dual_cache = DualCache()
    alert = logging.slack_alerting_instance
    alert.alerting = ["slack"]
    alert.alert_types = [AlertType.budget_alerts]
    alert.send_alert = AsyncMock()
    first = datetime(2026, 12, 2, tzinfo=timezone.utc)
    next_period = datetime(2026, 12, 3, tzinfo=timezone.utc)
    budget = AIToolBudget(tool_id="cursor", spend=0, max_budget=10, budget_reset_at=first)
    for spend in (7, 8, 9, 10, 11):
        await alert_ai_tool_budget(logging, "team", "member", budget, spend, first)
    await alert_ai_tool_budget(logging, "team", "other", budget, 8, first)
    await alert_ai_tool_budget(
        logging, "team", "member", budget.model_copy(update={"budget_reset_at": next_period}), 8, first
    )
    assert [
        (call.kwargs["user_info"].user_id, call.kwargs["user_info"].event) for call in alert.send_alert.await_args_list
    ] == [
        ("member", "threshold_crossed"),
        ("member", "budget_crossed"),
        ("other", "threshold_crossed"),
        ("member", "threshold_crossed"),
    ]
