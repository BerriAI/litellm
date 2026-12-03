from dataclasses import dataclass
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import httpx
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


@dataclass(frozen=True)
class _Membership:
    ai_tool_spend: tuple[AIToolBudgetRow, ...]


def _budget_prisma(
    teams: dict[tuple[str, str], AIToolBudgetRow],
    members: dict[tuple[str, str, str], AIToolBudgetRow],
    memberships: frozenset[tuple[str, str]],
) -> MagicMock:
    async def team_lookup(*, where: dict[str, dict[str, str]]) -> AIToolBudgetRow | None:
        key = where["team_id_tool_id"]
        return teams.get((key["team_id"], key["tool_id"]))

    async def member_lookup(*, where: dict[str, dict[str, str]], include: dict[str, object]) -> _Membership | None:
        key = where["user_id_team_id"]
        team_id, user_id = key["team_id"], key["user_id"]
        if (team_id, user_id) not in memberships:
            return None
        relation = include["ai_tool_spend"]
        tool_id = relation["where"]["tool_id"] if isinstance(relation, dict) else None
        return _Membership(
            tuple(
                row
                for (team, user, tool), row in members.items()
                if team == team_id and user == user_id and (tool_id is None or tool == tool_id)
            )
        )

    async def team_list(*, where: dict[str, object], **kwargs: object) -> list[AIToolBudgetRow]:
        return [
            row
            for (team_id, _), row in teams.items()
            if team_id == where["team_id"]
            and ("default_member_max_budget" not in where or row.default_member_max_budget is not None)
        ]

    prisma = MagicMock(spec=PrismaClient)
    prisma.writer_db.litellm_teamaitoolspend.find_unique = AsyncMock(side_effect=team_lookup)
    prisma.writer_db.litellm_teamaitoolspend.find_many = AsyncMock(side_effect=team_list)
    prisma.writer_db.litellm_teammembership.find_unique = AsyncMock(side_effect=member_lookup)
    prisma.writer_db.litellm_teamaitoolspend.upsert = AsyncMock()
    prisma.writer_db.litellm_teammemberaitoolspend.upsert = AsyncMock()
    return prisma


@pytest.mark.parametrize(
    "budget",
    [
        AIToolBudget(tool_id="cursor", spend=0.5, max_budget=1.0),
        AIToolBudgetUpdate(tool_id="cursor", max_budget=1.0),
    ],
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
    prisma = _budget_prisma(
        {},
        {
            ("team-1", "member-1", "claude-code"): AIToolBudgetRow(tool_id="claude-code", spend=0.04, max_budget=0.04),
            ("team-1", "member-1", "cursor"): AIToolBudgetRow(tool_id="cursor", spend=0.02, max_budget=0.04),
        },
        frozenset({("team-1", "member-1"), ("team-1", "member-2"), ("team-2", "member-1")}),
    )
    store = AIToolBudgetStore(prisma)

    with pytest.raises(BudgetExceededError, match="Budget exceeded for AI tool Claude Code"):
        await store.check("team-1", "member-1", "claude-code/2.1")
    await store.check("team-1", "member-1", "Cursor/1.0")
    await store.check("team-1", "member-2", "claude-code/2.1")
    await store.check("team-2", "member-1", "claude-code/2.1")


@pytest.mark.parametrize("user_id", ["member-1", "member-2", None])
@pytest.mark.asyncio
async def test_team_tool_limit_blocks_shared_spend_without_requiring_a_member(
    user_id: str | None,
) -> None:
    prisma = _budget_prisma(
        {("team-1", "claude-code"): AIToolBudgetRow(tool_id="claude-code", spend=0.04, max_budget=0.04)},
        {},
        frozenset(),
    )
    store = AIToolBudgetStore(prisma)
    with pytest.raises(BudgetExceededError, match=r"^Budget exceeded for AI tool Claude Code for team$"):
        await store.check("team-1", user_id, "claude-code/2.1")
    await store.check("team-1", user_id, "Cursor/1.0")
    await store.check("team-2", user_id, "claude-code/2.1")


@pytest.mark.asyncio
async def test_tool_default_limits_each_member_unless_the_member_has_an_override() -> None:
    prisma = _budget_prisma(
        {
            ("team-1", "cursor"): AIToolBudgetRow(
                tool_id="cursor", spend=4, max_budget=None, default_member_max_budget=1
            )
        },
        {
            ("team-1", "inherits", "cursor"): AIToolBudgetRow(tool_id="cursor", spend=1, max_budget=None),
            ("team-1", "override", "cursor"): AIToolBudgetRow(tool_id="cursor", spend=1, max_budget=2),
        },
        frozenset({("team-1", "inherits"), ("team-1", "override")}),
    )
    store = AIToolBudgetStore(prisma)

    with pytest.raises(BudgetExceededError, match="Budget exceeded for AI tool Cursor"):
        await store.check("team-1", "inherits", "Cursor/1.0")
    await store.check("team-1", "override", "Cursor/1.0")
    await store.check("team-1", "outsider", "Cursor/1.0")


@pytest.mark.asyncio
async def test_member_budget_list_keeps_overrides_and_unobserved_tool_defaults() -> None:
    prisma = _budget_prisma(
        {
            ("team", "cursor"): AIToolBudgetRow(tool_id="cursor", spend=4, max_budget=10, default_member_max_budget=1),
            ("team", "codex"): AIToolBudgetRow(tool_id="codex", spend=3, max_budget=None, default_member_max_budget=2),
        },
        {("team", "member", "cursor"): AIToolBudgetRow(tool_id="cursor", spend=1, max_budget=0)},
        frozenset({("team", "member")}),
    )
    store = AIToolBudgetStore(prisma)
    budgets = await store.list("team", "member")
    assert [(row.tool_id, row.spend, row.max_budget, row.limit_source) for row in budgets] == [
        ("codex", 0, 2, "team_default"),
        ("cursor", 1, 0, "override"),
    ]
    assert await store.list("team", "removed-member") == ()
    assert await store.get("team", "removed-member", "cursor") is None


@pytest.mark.asyncio
async def test_new_member_inherits_default_before_first_tool_charge() -> None:
    prisma = _budget_prisma(
        {("team", "cursor"): AIToolBudgetRow(tool_id="cursor", spend=0, max_budget=None, default_member_max_budget=0)},
        {},
        frozenset({("team", "member")}),
    )
    store = AIToolBudgetStore(prisma)
    with pytest.raises(BudgetExceededError, match="Budget exceeded for AI tool Cursor"):
        await store.check("team", "member", "Cursor/1.0")


@pytest.mark.asyncio
async def test_updating_tool_limit_preserves_omitted_default_and_duration() -> None:
    prisma = _budget_prisma({}, {}, frozenset())
    store = AIToolBudgetStore(prisma)
    await store.set_limit("team", None, "cursor", 5)
    team_update = prisma.writer_db.litellm_teamaitoolspend.upsert.await_args.kwargs["data"]
    assert team_update["update"] == {"max_budget": 5}
    assert team_update["create"]["team"] == {"connect": {"team_id": "team"}}

    await store.set_limit("team", "member", "cursor", None, budget_duration=None, update_duration=True)
    member_update = prisma.writer_db.litellm_teammemberaitoolspend.upsert.await_args.kwargs["data"]
    assert member_update["update"] == {"max_budget": None, "budget_duration": None}
    assert member_update["create"]["membership"] == {
        "connect": {"user_id_team_id": {"user_id": "member", "team_id": "team"}}
    }


@pytest.mark.asyncio
async def test_setting_a_default_on_a_member_does_not_write_a_tool_limit() -> None:
    prisma = _budget_prisma({}, {}, frozenset())
    with pytest.raises(ValueError, match="Set the default member limit on the team AI tool budget"):
        await AIToolBudgetStore(prisma).set_limit("team", "member", "cursor", 1, update_default=True)
    prisma.writer_db.litellm_teammemberaitoolspend.upsert.assert_not_awaited()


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
    [
        (7.99, None),
        (8.0, "threshold_crossed"),
        (10.0, "budget_crossed"),
        (12.0, "budget_crossed"),
    ],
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


@pytest.mark.parametrize(
    "error",
    [OSError("delivery failed"), ValueError("missing alert configuration"), httpx.ConnectError("delivery failed")],
)
@pytest.mark.asyncio
async def test_alert_delivery_errors_do_not_interrupt_spend_accounting(error: Exception) -> None:
    logging = MagicMock(spec=ProxyLogging)
    logging.internal_usage_cache = MagicMock()
    logging.internal_usage_cache.dual_cache = DualCache()
    logging.slack_alerting_instance = MagicMock()
    alert = logging.slack_alerting_instance
    alert.alerting = ["slack"]
    alert.alert_types = [AlertType.budget_alerts]
    alert.send_alert = AsyncMock(side_effect=error)
    await alert_ai_tool_budget(
        logging,
        "team",
        "member",
        AIToolBudget(tool_id="cursor", spend=1, max_budget=1),
        1,
        datetime.now(timezone.utc),
    )
    alert.send_alert.assert_awaited_once()
