import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm import BudgetExceededError
from litellm._logging import verbose_proxy_logger
from litellm.proxy.common_utils.timezone_utils import compute_budget_reset_at, get_budget_reset_settings
from litellm.types.integrations.slack_alerting import AlertType, Litellm_EntityType, WebhookEvent

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient, ProxyLogging


@dataclass(frozen=True, slots=True)
class AITool:
    id: str
    label: str
    pattern: str


AI_TOOLS: Final = (
    AITool(
        "claude-desktop",
        "Claude Desktop",
        r"^claude[-_ ]desktop\b|^claude-cli/\S+\s+\((?:[^)]*,\s*)?claude-desktop-3p\s*[,)]",
    ),
    AITool(
        "claude-code", "Claude Code", r"^(claude[-_ ]code|claude-user)\b|^claude-cli/\S+\s+\((?:[^)]*,\s*)?cli\s*[,)]"
    ),
    AITool("cursor", "Cursor", r"^cursor\b"),
    AITool("copilot", "GitHub Copilot", r"^(github[-_ ]?copilot(?:[-_ ]?chat)?|copilot)\b"),
    AITool("codex", "Codex", r"^codex(?:[ _/-]|$)"),
    AITool("opencode", "OpenCode", r"^opencode\b"),
    AITool("antigravity", "Antigravity", r"^(?:google[-_ ])?antigravity\b"),
    AITool("gemini-cli", "Gemini CLI", r"^gemini[-_ ]?cli\b"),
)
_KNOWN: Final = {tool.id: tool.label for tool in AI_TOOLS}
_UNKNOWN_PREFIX: Final = "user-agent:"


def ai_tool_id(user_agent: str | None) -> str | None:
    if not user_agent:
        return None
    agent: Final = user_agent.strip()
    matched: Final = next((tool.id for tool in AI_TOOLS if re.search(tool.pattern, agent, re.IGNORECASE)), None)
    if matched is not None:
        return matched
    product: Final = re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}(?=[/\s]|$)", agent)
    return f"{_UNKNOWN_PREFIX}{product[0].lower()}" if product is not None else None


AIToolBudgetDuration = Literal["1d", "7d", "30d"]


class AIToolBudget(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool_id: str
    spend: float
    max_budget: float | None
    default_member_max_budget: float | None = None
    limit_source: Literal["team_default", "override"] | None = None
    budget_duration: AIToolBudgetDuration | None = None
    budget_reset_at: datetime | None = None


class AIToolBudgetRow(AIToolBudget):
    window_spend: float | None = None
    window_end: datetime | None = None

    def for_period(self, now: datetime) -> AIToolBudget:
        if self.budget_duration is None:
            return AIToolBudget.model_validate(self.model_dump())
        reset_at: Final = ai_tool_reset_at(self.budget_duration, now)
        spend: Final = (self.window_spend or 0.0) if self.window_end == reset_at else 0.0
        return AIToolBudget.model_validate({**self.model_dump(), "spend": spend, "budget_reset_at": reset_at})


def ai_tool_reset_at(duration: AIToolBudgetDuration, now: datetime) -> datetime:
    return compute_budget_reset_at(duration, get_budget_reset_settings(), now).astimezone(timezone.utc)


def ai_tool_budget_alert_state(spend: float, limit: float) -> Literal["budget_crossed", "threshold_crossed"] | None:
    if spend >= limit:
        return "budget_crossed"
    if spend >= limit * 0.8:
        return "threshold_crossed"
    return None


async def alert_ai_tool_budget(
    proxy_logging: "ProxyLogging",
    team_id: str,
    user_id: str | None,
    budget: AIToolBudget,
    spend: float,
    now: datetime,
) -> None:
    alerting: Final = proxy_logging.slack_alerting_instance
    if alerting is None or not alerting.alerting or AlertType.budget_alerts not in alerting.alert_types:
        return
    limit: Final = budget.max_budget
    if limit is None:
        return
    state: Final = ai_tool_budget_alert_state(spend, limit)
    if state is None:
        return
    period: Final = budget.budget_reset_at
    ttl: Final = max(1, ceil((period - now).total_seconds())) if period else 100 * 365 * 24 * 3600
    key: Final = "budget_alerts:ai_tool:" + json.dumps((team_id, user_id, budget.tool_id, state, str(period)))
    try:
        claims: Final = proxy_logging.internal_usage_cache.dual_cache
        if await claims.async_increment_cache(key=key, value=1, ttl=ttl) != 1:
            return
        label: Final = _KNOWN.get(budget.tool_id, budget.tool_id.removeprefix(_UNKNOWN_PREFIX))
        scope: Final = f"team {team_id}" if user_id is None else f"member {user_id} on team {team_id}"
        status: Final = "Reached the limit" if state == "budget_crossed" else "Reached 80% of the limit"
        message: Final = f"{label} budget for {scope}: {status} (${spend:g} of ${limit:g})."
        await alerting.send_alert(
            message=message,
            level="High" if state == "budget_crossed" else "Medium",
            alert_type=AlertType.budget_alerts,
            alerting_metadata={},
            user_info=WebhookEvent(
                event=state,
                event_message=message,
                event_group=Litellm_EntityType.TEAM_MEMBER_AI_TOOL,
                team_id=team_id,
                user_id=user_id,
                spend=spend,
                max_budget=limit,
            ),
        )
    except Exception:  # noqa: BLE001  # a failed alert cannot interrupt spend accounting
        verbose_proxy_logger.exception("Failed to send AI tool budget alert")


_BUDGET_ROWS: Final = TypeAdapter(tuple[AIToolBudgetRow, ...])
_OBJECT_MAPPING: Final = TypeAdapter(Mapping[str, object])
AI_TOOL_SPEND_KEY: Final = TypeAdapter(tuple[str, str | None, str])
AI_TOOL_WINDOW_KEY: Final = TypeAdapter(tuple[str, str | None, str, AIToolBudgetDuration, datetime])
AI_TOOL_COUNTER_PREFIX: Final = "spend:team_member_ai_tool:"
TEAM_AI_TOOL_COUNTER_PREFIX: Final = "spend:team_ai_tool:"


def ai_tool_spend_key(team_id: str, user_id: str | None, tool_id: str) -> str:
    return AI_TOOL_SPEND_KEY.dump_json((team_id, user_id, tool_id)).decode()


def ai_tool_counter(team_id: str, user_id: str | None, tool_id: str) -> str:
    prefix: Final = TEAM_AI_TOOL_COUNTER_PREFIX if user_id is None else AI_TOOL_COUNTER_PREFIX
    return prefix + ai_tool_spend_key(team_id, user_id, tool_id)


def ai_tool_window_key(
    team_id: str, user_id: str | None, tool_id: str, duration: AIToolBudgetDuration, reset_at: datetime
) -> str:
    return AI_TOOL_WINDOW_KEY.dump_json((team_id, user_id, tool_id, duration, reset_at)).decode()


def ai_tool_window_counter(user_id: str | None, key: str) -> str:
    return (TEAM_AI_TOOL_COUNTER_PREFIX if user_id is None else AI_TOOL_COUNTER_PREFIX) + key


def request_ai_tool_id(proxy_request: object) -> str | None:
    try:
        request: Final = _OBJECT_MAPPING.validate_python(proxy_request)
        headers: Final = _OBJECT_MAPPING.validate_python(request.get("headers"))
    except ValidationError:
        return None
    user_agent: Final = headers.get("user-agent")
    return ai_tool_id(user_agent) if isinstance(user_agent, str) else None


def spend_ai_tool_id(kwargs: Mapping[str, object]) -> str | None:
    try:
        params: Final = _OBJECT_MAPPING.validate_python(kwargs.get("litellm_params", {}))
    except ValidationError:
        return None
    tool_id: Final = params.get("ai_tool_id")
    if isinstance(tool_id, str):
        return tool_id
    return request_ai_tool_id(params.get("proxy_server_request") or kwargs.get("proxy_server_request"))


@dataclass(frozen=True, slots=True)
class AIToolBudgetStore:
    prisma: "PrismaClient"

    async def list(self, team_id: str, user_id: str | None) -> tuple[AIToolBudget, ...]:
        now: Final = datetime.now(timezone.utc)
        if user_id is None:
            rows: Final = _BUDGET_ROWS.validate_python(
                await self.prisma.writer_db.query_raw(
                    "SELECT tool_id, spend, max_budget, default_member_max_budget, budget_duration, window_spend, "
                    "window_end AT TIME ZONE 'UTC' AS window_end FROM \"LiteLLM_TeamAIToolSpend\" "
                    "WHERE team_id = $1 ORDER BY tool_id",
                    team_id,
                )
            )
            return tuple(row.for_period(now) for row in rows)
        member_rows: Final = _BUDGET_ROWS.validate_python(
            await self.prisma.writer_db.query_raw(
                "SELECT COALESCE(member.tool_id, team.tool_id) AS tool_id, COALESCE(member.spend, 0) AS spend, "
                "COALESCE(member.max_budget, team.default_member_max_budget) AS max_budget, "
                "team.default_member_max_budget, CASE WHEN member.max_budget IS NOT NULL THEN 'override' "
                "WHEN team.default_member_max_budget IS NOT NULL THEN 'team_default' END AS limit_source, "
                "member.budget_duration, member.window_spend, member.window_end AT TIME ZONE 'UTC' AS window_end "
                'FROM (SELECT * FROM "LiteLLM_TeamMemberAIToolSpend" WHERE team_id = $1 AND user_id = $2) member '
                'FULL JOIN (SELECT * FROM "LiteLLM_TeamAIToolSpend" '
                "WHERE team_id = $1 AND default_member_max_budget IS NOT NULL) team USING (tool_id) "
                "ORDER BY tool_id",
                team_id,
                user_id,
            )
        )
        return tuple(row.for_period(now) for row in member_rows)

    async def set_limit(
        self,
        team_id: str,
        user_id: str | None,
        tool_id: str,
        max_budget: float | None,
        default_member_max_budget: float | None = None,
        update_default: bool = False,
        budget_duration: AIToolBudgetDuration | None = None,
        update_duration: bool = False,
    ) -> None:
        if tool_id not in _KNOWN and not re.fullmatch(r"user-agent:[a-z0-9][a-z0-9_.-]{0,127}", tool_id):
            raise ValueError("Unknown AI tool")
        if user_id is None:
            await self.prisma.writer_db.execute_raw(
                'INSERT INTO "LiteLLM_TeamAIToolSpend" AS tool '
                "(team_id, tool_id, max_budget, default_member_max_budget, budget_duration) "
                'SELECT team_id, $2, $3::double precision, $4::double precision, $6::text FROM "LiteLLM_TeamTable" '
                "WHERE team_id = $1 ON CONFLICT (team_id, tool_id) DO UPDATE SET max_budget = EXCLUDED.max_budget, "
                "default_member_max_budget = CASE WHEN $5 THEN EXCLUDED.default_member_max_budget "
                "ELSE tool.default_member_max_budget END, "
                "budget_duration = CASE WHEN $7 THEN EXCLUDED.budget_duration ELSE tool.budget_duration END",
                team_id,
                tool_id,
                max_budget,
                default_member_max_budget,
                update_default,
                budget_duration,
                update_duration,
            )
            return
        if update_default:
            raise ValueError("Set the default member limit on the team AI tool budget.")
        await self.prisma.writer_db.execute_raw(
            'INSERT INTO "LiteLLM_TeamMemberAIToolSpend" AS tool (team_id, user_id, tool_id, max_budget, budget_duration) '
            'SELECT team_id, user_id, $3, $4::double precision, $5::text FROM "LiteLLM_TeamMembership" '
            "WHERE team_id = $1 AND user_id = $2 "
            "ON CONFLICT (team_id, user_id, tool_id) DO UPDATE SET max_budget = EXCLUDED.max_budget, "
            "budget_duration = CASE WHEN $6 THEN EXCLUDED.budget_duration ELSE tool.budget_duration END",
            team_id,
            user_id,
            tool_id,
            max_budget,
            budget_duration,
            update_duration,
        )

    async def get(self, team_id: str, user_id: str | None, tool_id: str) -> AIToolBudgetRow | None:
        if user_id is None:
            rows: Final = _BUDGET_ROWS.validate_python(
                await self.prisma.writer_db.query_raw(
                    "SELECT tool_id, spend, max_budget, default_member_max_budget, budget_duration, window_spend, "
                    "window_end AT TIME ZONE 'UTC' AS window_end FROM \"LiteLLM_TeamAIToolSpend\" "
                    "WHERE team_id = $1 AND tool_id = $2",
                    team_id,
                    tool_id,
                )
            )
            return rows[0] if rows else None
        member_rows: Final = _BUDGET_ROWS.validate_python(
            await self.prisma.writer_db.query_raw(
                "SELECT $3::text AS tool_id, COALESCE(tool.spend, 0) AS spend, tool.max_budget, "
                "tool.budget_duration, tool.window_spend, tool.window_end AT TIME ZONE 'UTC' AS window_end "
                'FROM "LiteLLM_TeamMembership" member LEFT JOIN "LiteLLM_TeamMemberAIToolSpend" tool '
                "ON tool.team_id = member.team_id AND tool.user_id = member.user_id AND tool.tool_id = $3 "
                "WHERE member.team_id = $1 AND member.user_id = $2",
                team_id,
                user_id,
                tool_id,
            )
        )
        return member_rows[0] if member_rows else None

    async def check(self, team_id: str | None, user_id: str | None, user_agent: str | None) -> None:
        tool_id: Final = ai_tool_id(user_agent)
        if tool_id is None or not team_id:
            return
        team_budget: Final = await self.get(team_id, None, tool_id)
        now: Final = datetime.now(timezone.utc)
        await self._check_limit(team_id, None, tool_id, team_budget.for_period(now) if team_budget else None)
        if user_id:
            member_budget: Final = await self.get(team_id, user_id, tool_id)
            default: Final = team_budget.default_member_max_budget if team_budget is not None else None
            if member_budget is not None and member_budget.max_budget is not None:
                await self._check_limit(team_id, user_id, tool_id, member_budget.for_period(now))
            elif member_budget is not None and default is not None:
                await self._check_limit(
                    team_id,
                    user_id,
                    tool_id,
                    member_budget.for_period(now).model_copy(update={"max_budget": default}),
                )

    async def _check_limit(self, team_id: str, user_id: str | None, tool_id: str, budget: AIToolBudget | None) -> None:
        from litellm.proxy.proxy_server import get_current_spend

        if budget is None or budget.max_budget is None:
            return
        counter: Final = (
            ai_tool_window_counter(
                user_id, ai_tool_window_key(team_id, user_id, tool_id, budget.budget_duration, budget.budget_reset_at)
            )
            if budget.budget_duration is not None and budget.budget_reset_at is not None
            else ai_tool_counter(team_id, user_id, tool_id)
        )
        spend: Final = await get_current_spend(
            counter_key=counter,
            fallback_spend=budget.spend,
            max_budget=budget.max_budget,
        )
        if spend >= budget.max_budget:
            label: Final = _KNOWN.get(tool_id, tool_id.removeprefix(_UNKNOWN_PREFIX))
            scope: Final = " for team" if user_id is None else "."
            raise BudgetExceededError(
                current_cost=spend,
                max_budget=budget.max_budget,
                message=f"Budget exceeded for AI tool {label}{scope}",
                entity_type="team_ai_tool" if user_id is None else "team_member_ai_tool",
                entity_id=tool_id,
            )
