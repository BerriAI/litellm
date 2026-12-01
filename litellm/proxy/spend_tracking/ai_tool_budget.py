import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm import BudgetExceededError

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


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


class AIToolBudget(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool_id: str
    spend: float
    max_budget: float | None


_BUDGET_ROWS: Final = TypeAdapter(tuple[AIToolBudget, ...])
_OBJECT_MAPPING: Final = TypeAdapter(Mapping[str, object])
AI_TOOL_SPEND_KEY: Final = TypeAdapter(tuple[str, str, str])
AI_TOOL_COUNTER_PREFIX: Final = "spend:team_member_ai_tool:"


def ai_tool_spend_key(team_id: str, user_id: str, tool_id: str) -> str:
    return AI_TOOL_SPEND_KEY.dump_json((team_id, user_id, tool_id)).decode()


def ai_tool_counter(team_id: str, user_id: str, tool_id: str) -> str:
    return AI_TOOL_COUNTER_PREFIX + ai_tool_spend_key(team_id, user_id, tool_id)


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

    async def list(self, team_id: str, user_id: str) -> tuple[AIToolBudget, ...]:
        return _BUDGET_ROWS.validate_python(
            await self.prisma.writer_db.query_raw(
                'SELECT tool_id, spend, max_budget FROM "LiteLLM_TeamMemberAIToolSpend" '
                "WHERE team_id = $1 AND user_id = $2 ORDER BY tool_id",
                team_id,
                user_id,
            )
        )

    async def set_limit(self, team_id: str, user_id: str, tool_id: str, max_budget: float | None) -> None:
        if tool_id not in _KNOWN and not re.fullmatch(r"user-agent:[a-z0-9][a-z0-9_.-]{0,127}", tool_id):
            raise ValueError("Unknown AI tool")
        await self.prisma.writer_db.execute_raw(
            'INSERT INTO "LiteLLM_TeamMemberAIToolSpend" (team_id, user_id, tool_id, max_budget) '
            'SELECT team_id, user_id, $3, $4::double precision FROM "LiteLLM_TeamMembership" '
            "WHERE team_id = $1 AND user_id = $2 "
            "ON CONFLICT (team_id, user_id, tool_id) DO UPDATE SET max_budget = EXCLUDED.max_budget",
            team_id,
            user_id,
            tool_id,
            max_budget,
        )

    async def get(self, team_id: str, user_id: str, tool_id: str) -> AIToolBudget | None:
        rows: Final = _BUDGET_ROWS.validate_python(
            await self.prisma.writer_db.query_raw(
                'SELECT tool.tool_id, tool.spend, tool.max_budget FROM "LiteLLM_TeamMemberAIToolSpend" tool '
                'JOIN "LiteLLM_TeamMembership" member USING (team_id, user_id) '
                "WHERE team_id = $1 AND user_id = $2 AND tool.tool_id = $3",
                team_id,
                user_id,
                tool_id,
            )
        )
        return rows[0] if rows else None

    async def check(self, team_id: str | None, user_id: str | None, user_agent: str | None) -> None:
        from litellm.proxy.proxy_server import get_current_spend

        tool_id: Final = ai_tool_id(user_agent)
        if tool_id is None or not team_id or not user_id:
            return
        budget: Final = await self.get(team_id, user_id, tool_id)
        if budget is None or budget.max_budget is None:
            return
        spend: Final = await get_current_spend(
            counter_key=ai_tool_counter(team_id, user_id, tool_id),
            fallback_spend=budget.spend,
            max_budget=budget.max_budget,
        )
        if spend >= budget.max_budget:
            raise BudgetExceededError(
                current_cost=spend,
                max_budget=budget.max_budget,
                message=f"Budget exceeded for AI tool {_KNOWN.get(tool_id, tool_id.removeprefix(_UNKNOWN_PREFIX))}.",
                entity_type="team_member_ai_tool",
                entity_id=tool_id,
            )
