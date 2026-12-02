import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm import BudgetExceededError
from litellm._internal_context import service_target
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.proxy.common_utils.timezone_utils import compute_budget_reset_at, get_budget_reset_settings
from litellm.repositories.prisma_protocols import TableActions
from litellm.types.integrations.slack_alerting import AlertType, Litellm_EntityType, WebhookEvent

if TYPE_CHECKING:
    from prisma import models as prisma_models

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


AIToolBudgetDuration: TypeAlias = Literal["1d", "7d", "30d"]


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
    if not alerting.alerting or AlertType.budget_alerts not in alerting.alert_types:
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
        with service_target("budget_alerts"):
            claim: Final = await claims.async_increment_cache(  # pyright: ignore[reportUnknownMemberType]  # DualCache forwards untyped backend kwargs
                key=key, value=1, ttl=ttl
            )
        if claim != 1:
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
    except (OSError, ValueError, httpx.HTTPError):
        verbose_proxy_logger.exception("Failed to send AI tool budget alert")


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


def _member_budget(budget: AIToolBudget, default: float | None) -> AIToolBudget:
    if budget.max_budget is not None:
        return budget.model_copy(update={"default_member_max_budget": default, "limit_source": "override"})
    if default is not None:
        return budget.model_copy(
            update={
                "max_budget": default,
                "default_member_max_budget": default,
                "limit_source": "team_default",
            }
        )
    return budget


class _AIToolBudgetDatabase(Protocol):
    @property
    def litellm_teamaitoolspend(
        self,
    ) -> "TableActions[prisma_models.LiteLLM_TeamAIToolSpend]": ...

    @property
    def litellm_teammemberaitoolspend(
        self,
    ) -> "TableActions[prisma_models.LiteLLM_TeamMemberAIToolSpend]": ...

    @property
    def litellm_teammembership(
        self,
    ) -> "TableActions[prisma_models.LiteLLM_TeamMembership]": ...


@dataclass(frozen=True, slots=True)
class AIToolBudgetStore:
    prisma: "PrismaClient"

    @property
    def _db(self) -> _AIToolBudgetDatabase:
        return require_attributes(
            self.prisma.writer_db,
            _AIToolBudgetDatabase,
            "litellm_teamaitoolspend",
            "litellm_teammemberaitoolspend",
            "litellm_teammembership",
        )

    async def list(self, team_id: str, user_id: str | None) -> tuple[AIToolBudget, ...]:
        now: Final = datetime.now(timezone.utc)
        if user_id is None:
            rows: Final = await self._db.litellm_teamaitoolspend.find_many(
                where={"team_id": team_id}, order={"tool_id": "asc"}
            )
            return tuple(AIToolBudgetRow.model_validate(row, from_attributes=True).for_period(now) for row in rows)
        membership: Final = await self._db.litellm_teammembership.find_unique(
            where={"user_id_team_id": {"user_id": user_id, "team_id": team_id}},
            include={"ai_tool_spend": True},
        )
        if membership is None:
            return ()
        member_budgets: Final = {
            row.tool_id: AIToolBudgetRow.model_validate(row, from_attributes=True).for_period(now)
            for row in membership.ai_tool_spend or ()
        }
        defaults: Final = await self._db.litellm_teamaitoolspend.find_many(
            where={"team_id": team_id, "default_member_max_budget": {"not": None}}
        )
        default_limits: Final = {row.tool_id: row.default_member_max_budget for row in defaults}
        return tuple(
            _member_budget(
                member_budgets.get(tool_id) or AIToolBudget(tool_id=tool_id, spend=0, max_budget=None),
                default_limits.get(tool_id),
            )
            for tool_id in sorted(default_limits.keys() | member_budgets.keys())
        )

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
        update: Final = {
            "max_budget": max_budget,
            **({"budget_duration": budget_duration} if update_duration else {}),
        }
        if user_id is None:
            await self._db.litellm_teamaitoolspend.upsert(
                where={"team_id_tool_id": {"team_id": team_id, "tool_id": tool_id}},
                data={
                    "create": {
                        "tool_id": tool_id,
                        "max_budget": max_budget,
                        "default_member_max_budget": default_member_max_budget,
                        "budget_duration": budget_duration,
                        "team": {"connect": {"team_id": team_id}},
                    },
                    "update": {
                        **update,
                        **({"default_member_max_budget": default_member_max_budget} if update_default else {}),
                    },
                },
            )
            return
        if update_default:
            raise ValueError("Set the default member limit on the team AI tool budget.")
        await self._db.litellm_teammemberaitoolspend.upsert(
            where={
                "team_id_user_id_tool_id": {
                    "team_id": team_id,
                    "user_id": user_id,
                    "tool_id": tool_id,
                }
            },
            data={
                "create": {
                    "tool_id": tool_id,
                    "max_budget": max_budget,
                    "budget_duration": budget_duration,
                    "membership": {"connect": {"user_id_team_id": {"user_id": user_id, "team_id": team_id}}},
                },
                "update": update,
            },
        )

    async def get(self, team_id: str, user_id: str | None, tool_id: str) -> AIToolBudgetRow | None:
        if user_id is None:
            row: Final = await self._db.litellm_teamaitoolspend.find_unique(
                where={"team_id_tool_id": {"team_id": team_id, "tool_id": tool_id}}
            )
            return AIToolBudgetRow.model_validate(row, from_attributes=True) if row is not None else None
        membership: Final = await self._db.litellm_teammembership.find_unique(
            where={"user_id_team_id": {"user_id": user_id, "team_id": team_id}},
            include={"ai_tool_spend": {"where": {"tool_id": tool_id}}},
        )
        if membership is None:
            return None
        if membership.ai_tool_spend:
            return AIToolBudgetRow.model_validate(membership.ai_tool_spend[0], from_attributes=True)
        return AIToolBudgetRow(tool_id=tool_id, spend=0, max_budget=None)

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
            if member_budget is not None:
                await self._check_limit(
                    team_id,
                    user_id,
                    tool_id,
                    _member_budget(member_budget.for_period(now), default),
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
