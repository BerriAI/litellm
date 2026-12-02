import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm import BudgetExceededError
from litellm._internal_context import service_target
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.proxy.common_utils.timezone_utils import compute_budget_reset_at, get_budget_reset_settings
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.prisma_protocols import TableActions

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient


AgentBudgetDuration: TypeAlias = Literal["1d", "7d", "30d"]
WILDCARD_AGENT_ID: Final = "*"
_DURATION_MAP: Final[Mapping[str, AgentBudgetDuration]] = {"1d": "1d", "7d": "7d", "30d": "30d"}
_BUDGET_ENTRY_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _parse_limit(raw_limit: object) -> float | None:
    if raw_limit is None:
        return None
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, (int, float)) or float(raw_limit) < 0:
        raise ValueError("budget_limit must be a non-negative number.")
    return float(raw_limit)


def _parse_duration(raw_duration: object) -> AgentBudgetDuration | None:
    if raw_duration is None:
        return None
    if not isinstance(raw_duration, str) or raw_duration not in _DURATION_MAP:
        raise ValueError("time_period must be one of '1d', '7d', or '30d'.")
    return _DURATION_MAP[raw_duration]


def _parse_budget_entry(raw: object) -> tuple[float | None, AgentBudgetDuration | None, bool]:
    """Parse one GenericBudgetConfigType entry into (max_budget, budget_duration, update_duration)."""
    if raw is None:
        return None, None, True
    if not isinstance(raw, Mapping):
        raise TypeError("Agent budget entry must be an object with budget_limit/max_budget and optional time_period.")
    entry: Final = _BUDGET_ENTRY_ADAPTER.validate_python(raw)
    raw_limit: Final = entry.get("budget_limit") if "budget_limit" in entry else entry.get("max_budget")
    has_duration: Final = "time_period" in entry or "budget_duration" in entry
    raw_duration: Final = entry.get("time_period") if "time_period" in entry else entry.get("budget_duration")
    return _parse_limit(raw_limit), _parse_duration(raw_duration), has_duration


def build_agent_budget_usage_map(rows: tuple["AgentBudget", ...]) -> Mapping[str, Mapping[str, object]]:
    return {
        row.agent_id: {
            "agent_id": row.agent_id,
            "agent_name": row.agent_name,
            "spend": row.spend,
            "max_budget": row.max_budget,
            "default_member_max_budget": row.default_member_max_budget,
            "limit_source": row.limit_source,
            "budget_duration": row.budget_duration,
            "budget_reset_at": row.budget_reset_at.isoformat() if row.budget_reset_at is not None else None,
        }
        for row in rows
    }


def _resolve_wildcard_budget(
    exact_budget: "AgentBudget | None",
    wildcard_budget: "AgentBudget | None",
    canonical_agent_id: str,
) -> "AgentBudget | None":
    if exact_budget is not None and exact_budget.max_budget is not None:
        return exact_budget
    if wildcard_budget is not None and wildcard_budget.max_budget is not None:
        return AgentBudget(
            agent_id=canonical_agent_id,
            spend=exact_budget.spend if exact_budget is not None else 0.0,
            max_budget=wildcard_budget.max_budget,
            budget_duration=wildcard_budget.budget_duration,
        )
    return exact_budget


class AgentBudget(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    agent_name: str | None = None
    spend: float
    max_budget: float | None
    default_member_max_budget: float | None = None
    limit_source: Literal["team_default", "override"] | None = None
    budget_duration: AgentBudgetDuration | None = None
    budget_reset_at: datetime | None = None


class DiscoveredAgent(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    agent_name: str | None = None
    registered: bool
    spend: float = 0.0
    max_budget: float | None = None
    budget_duration: AgentBudgetDuration | None = None
    user_count: int = 0
    team_count: int = 0


class AgentConsumerSpend(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope: Literal["user", "team", "team_member"]
    user_id: str | None = None
    team_id: str | None = None
    spend: float
    max_budget: float | None = None
    default_member_max_budget: float | None = None
    budget_duration: AgentBudgetDuration | None = None


class AgentConsumersResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    agent_name: str | None = None
    registered: bool
    spend: float
    max_budget: float | None = None
    budget_duration: AgentBudgetDuration | None = None
    users: tuple[AgentConsumerSpend, ...] = ()
    teams: tuple[AgentConsumerSpend, ...] = ()
    team_members: tuple[AgentConsumerSpend, ...] = ()


class AgentBudgetRow(AgentBudget):
    window_spend: float | None = None
    window_end: datetime | None = None

    def for_period(self, now: datetime) -> AgentBudget:
        if self.budget_duration is None:
            return AgentBudget.model_validate(self.model_dump())
        reset_at: Final = agent_budget_reset_at(self.budget_duration, now)
        spend: Final = (self.window_spend or 0.0) if self.window_end == reset_at else 0.0
        return AgentBudget.model_validate({**self.model_dump(), "spend": spend, "budget_reset_at": reset_at})


def agent_budget_reset_at(duration: AgentBudgetDuration, now: datetime) -> datetime:
    return compute_budget_reset_at(duration, get_budget_reset_settings(), now).astimezone(timezone.utc)


_AGENT_SCOPE_KEY: Final = TypeAdapter(tuple[str, str | None, str | None, str])
_AGENT_WINDOW_KEY: Final = TypeAdapter(tuple[str, str | None, str | None, str, AgentBudgetDuration, datetime])
AGENT_GLOBAL_COUNTER_PREFIX: Final = "spend:agent_global:"
TEAM_AGENT_COUNTER_PREFIX: Final = "spend:team_agent:"
TEAM_MEMBER_AGENT_COUNTER_PREFIX: Final = "spend:team_member_agent:"
USER_AGENT_COUNTER_PREFIX: Final = "spend:user_agent:"


def agent_budget_counter(
    scope: Literal["agent", "team_agent", "team_member_agent", "user_agent"],
    team_id: str | None,
    user_id: str | None,
    agent_id: str,
    duration: AgentBudgetDuration | None = None,
    reset_at: datetime | None = None,
) -> str:
    prefix: Final = {
        "agent": AGENT_GLOBAL_COUNTER_PREFIX,
        "team_agent": TEAM_AGENT_COUNTER_PREFIX,
        "team_member_agent": TEAM_MEMBER_AGENT_COUNTER_PREFIX,
        "user_agent": USER_AGENT_COUNTER_PREFIX,
    }[scope]
    if duration is not None and reset_at is not None:
        return prefix + _AGENT_WINDOW_KEY.dump_json((scope, team_id, user_id, agent_id, duration, reset_at)).decode()
    return prefix + _AGENT_SCOPE_KEY.dump_json((scope, team_id, user_id, agent_id)).decode()


def resolve_request_agent_id(
    key_agent_id: str | None,
    invoked_agent_id: str | None,
    headers: Mapping[str, object],
) -> str | None:
    if invoked_agent_id:
        return invoked_agent_id
    if key_agent_id:
        return key_agent_id
    raw: Final = next((v for k, v in headers.items() if k.lower() == "x-litellm-agent-id"), None)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _member_budget(budget: AgentBudget, default: float | None) -> AgentBudget:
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


class _AgentBudgetDatabase(Protocol):
    @property
    def litellm_agentstable(self) -> "TableActions[prisma_models.LiteLLM_AgentsTable]": ...

    @property
    def litellm_teamagentspend(self) -> "TableActions[prisma_models.LiteLLM_TeamAgentSpend]": ...

    @property
    def litellm_teammemberagentspend(self) -> "TableActions[prisma_models.LiteLLM_TeamMemberAgentSpend]": ...

    @property
    def litellm_useragentspend(self) -> "TableActions[prisma_models.LiteLLM_UserAgentSpend]": ...

    @property
    def litellm_teammembership(self) -> "TableActions[prisma_models.LiteLLM_TeamMembership]": ...


async def _read_counter(counter_key: str, fallback_spend: float) -> float:
    from litellm.proxy.proxy_server import redis_usage_cache

    if redis_usage_cache is None:
        return fallback_spend
    try:
        with service_target("spend_counters"):
            raw: Final[object] = await redis_usage_cache.async_get_cache(key=counter_key)
        if isinstance(raw, (int, float)):
            return max(fallback_spend, float(raw))
        if isinstance(raw, str):
            return max(fallback_spend, float(raw))
    except Exception:  # noqa: BLE001  # redis counter read is best-effort; DB remains authoritative
        verbose_proxy_logger.debug("Failed to read agent budget redis counter %s", counter_key)
    return fallback_spend


async def _increment_counter(prisma: "PrismaClient", counter_key: str, spend: float) -> None:
    from litellm.proxy.proxy_server import redis_usage_cache

    if redis_usage_cache is None:
        return
    try:
        with service_target("spend_counters"):
            _ = await redis_usage_cache.async_increment(key=counter_key, value=spend)
    except Exception:  # noqa: BLE001  # redis counter update is best-effort; DB remains authoritative
        verbose_proxy_logger.debug("Failed to increment agent budget redis counter %s", counter_key)


@dataclass(frozen=True, slots=True)
class AgentBudgetStore:
    prisma: "PrismaClient"

    @staticmethod
    def is_available(prisma: "PrismaClient | None") -> bool:
        if prisma is None:
            return False
        db: Final[object] = getattr(prisma, "writer_db", None)
        if db is None:
            return False
        for table_name in (
            "litellm_agentstable",
            "litellm_teamagentspend",
            "litellm_teammemberagentspend",
            "litellm_useragentspend",
        ):
            table: object = getattr(db, table_name, None)
            if table is None or not inspect.iscoroutinefunction(getattr(table, "find_many", None)):
                return False
            if not inspect.iscoroutinefunction(getattr(table, "find_unique", None)):
                return False
        return True

    @property
    def _db(self) -> _AgentBudgetDatabase:
        return require_attributes(
            self.prisma.writer_db,
            _AgentBudgetDatabase,
            "litellm_agentstable",
            "litellm_teamagentspend",
            "litellm_teammemberagentspend",
            "litellm_useragentspend",
            "litellm_teammembership",
        )

    async def _agent_names(self, agent_ids: frozenset[str]) -> Mapping[str, str]:
        if not agent_ids:
            return {}
        rows: Final = await find_many_in(self._db.litellm_agentstable, "agent_id", sorted(agent_ids))
        return {row.agent_id: row.agent_name for row in rows}

    async def _resolve_agent(self, agent_id: str) -> "prisma_models.LiteLLM_AgentsTable | None":
        row: Final = await self._db.litellm_agentstable.find_unique(where={"agent_id": agent_id})
        if row is not None:
            return row
        return await self._db.litellm_agentstable.find_unique(where={"agent_name": agent_id})

    async def search_agents(
        self,
        search: str | None = None,
        include_discovered: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[DiscoveredAgent, ...]:
        registered_rows: Final = await self._db.litellm_agentstable.find_many(order={"agent_name": "asc"})
        user_rows: Final[Sequence[prisma_models.LiteLLM_UserAgentSpend]] = (
            await self._db.litellm_useragentspend.find_many() if include_discovered else ()
        )
        team_rows: Final[Sequence[prisma_models.LiteLLM_TeamAgentSpend]] = (
            await self._db.litellm_teamagentspend.find_many() if include_discovered else ()
        )
        member_rows: Final[Sequence[prisma_models.LiteLLM_TeamMemberAgentSpend]] = (
            await self._db.litellm_teammemberagentspend.find_many() if include_discovered else ()
        )

        users_by_agent: Final[dict[str, set[str]]] = {}  # mutable-ok: local grouping accumulator
        teams_by_agent: Final[dict[str, set[str]]] = {}  # mutable-ok: local grouping accumulator
        observed_spend: Final[dict[str, float]] = {}  # mutable-ok: local spend accumulator

        for urow in user_rows:
            users_by_agent.setdefault(urow.agent_id, set()).add(urow.user_id)
            observed_spend[urow.agent_id] = observed_spend.get(urow.agent_id, 0.0) + float(urow.spend or 0.0)
        for trow in team_rows:
            teams_by_agent.setdefault(trow.agent_id, set()).add(trow.team_id)
            observed_spend[trow.agent_id] = max(observed_spend.get(trow.agent_id, 0.0), float(trow.spend or 0.0))
        for mrow in member_rows:
            users_by_agent.setdefault(mrow.agent_id, set()).add(mrow.user_id)
            teams_by_agent.setdefault(mrow.agent_id, set()).add(mrow.team_id)
            observed_spend[mrow.agent_id] = max(observed_spend.get(mrow.agent_id, 0.0), float(mrow.spend or 0.0))

        registered_ids: Final = frozenset(row.agent_id for row in registered_rows)
        registered_names: Final = frozenset(row.agent_name for row in registered_rows if row.agent_name)
        valid_durations: Final = frozenset(("1d", "7d", "30d"))

        def _parse_duration(raw: str | None) -> AgentBudgetDuration | None:
            if raw == "1d":
                return "1d"
            if raw == "7d":
                return "7d"
            if raw == "30d":
                return "30d"
            return None

        items: Final[list[DiscoveredAgent]] = [  # mutable-ok: local list sorted and sliced before returning tuple
            DiscoveredAgent(
                agent_id=row.agent_id,
                agent_name=row.agent_name,
                registered=True,
                spend=max(
                    float(row.spend or 0.0),
                    observed_spend.get(row.agent_id, 0.0),
                    observed_spend.get(row.agent_name or "", 0.0),
                ),
                max_budget=row.max_budget,
                budget_duration=_parse_duration(
                    row.budget_duration if row.budget_duration in valid_durations else None
                ),
                user_count=len(
                    users_by_agent.get(row.agent_id, set()) | users_by_agent.get(row.agent_name or "", set())
                ),
                team_count=len(
                    teams_by_agent.get(row.agent_id, set()) | teams_by_agent.get(row.agent_name or "", set())
                ),
            )
            for row in registered_rows
        ]
        if include_discovered:
            discovered_ids: Final = frozenset(
                aid
                for aid in (users_by_agent.keys() | teams_by_agent.keys() | observed_spend.keys())
                if aid not in registered_ids and aid not in registered_names
            )
            items.extend(
                DiscoveredAgent(
                    agent_id=aid,
                    agent_name=None,
                    registered=False,
                    spend=observed_spend.get(aid, 0.0),
                    max_budget=None,
                    budget_duration=None,
                    user_count=len(users_by_agent.get(aid, set())),
                    team_count=len(teams_by_agent.get(aid, set())),
                )
                for aid in sorted(discovered_ids)
            )

        needle: Final = search.strip().lower() if search and search.strip() else None
        filtered: Final = (
            [
                item
                for item in items
                if needle in item.agent_id.lower()
                or (item.agent_name is not None and needle in item.agent_name.lower())
            ]
            if needle is not None
            else items
        )
        ordered: Final = sorted(filtered, key=lambda item: (-item.spend, not item.registered, item.agent_id))
        return tuple(ordered[offset : offset + limit])

    async def list_consumers(self, agent_id: str) -> AgentConsumersResponse:
        now: Final = datetime.now(timezone.utc)
        agent_row: Final = await self._resolve_agent(agent_id)
        match_ids: Final = (
            sorted({agent_row.agent_id, agent_row.agent_name} - {None}) if agent_row is not None else [agent_id]
        )
        canonical_id: Final = agent_row.agent_id if agent_row is not None else agent_id
        user_rows: Final = await self._db.litellm_useragentspend.find_many(
            where={"agent_id": {"in": match_ids}},  # bounded-ok: at most 2 values (agent_id and agent_name)
            order={"spend": "desc"},
        )
        team_rows: Final = await self._db.litellm_teamagentspend.find_many(
            where={"agent_id": {"in": match_ids}},  # bounded-ok: at most 2 values (agent_id and agent_name)
            order={"spend": "desc"},
        )
        member_rows: Final = await self._db.litellm_teammemberagentspend.find_many(
            where={"agent_id": {"in": match_ids}},  # bounded-ok: at most 2 values (agent_id and agent_name)
            order={"spend": "desc"},
        )

        users: Final = tuple(
            AgentConsumerSpend(
                scope="user",
                user_id=row.user_id,
                spend=AgentBudgetRow.model_validate(row, from_attributes=True).for_period(now).spend,
                max_budget=row.max_budget,
                budget_duration=AgentBudgetRow.model_validate(row, from_attributes=True)
                .for_period(now)
                .budget_duration,
            )
            for row in user_rows
        )
        teams: Final = tuple(
            AgentConsumerSpend(
                scope="team",
                team_id=row.team_id,
                spend=AgentBudgetRow.model_validate(row, from_attributes=True).for_period(now).spend,
                max_budget=row.max_budget,
                default_member_max_budget=row.default_member_max_budget,
                budget_duration=AgentBudgetRow.model_validate(row, from_attributes=True)
                .for_period(now)
                .budget_duration,
            )
            for row in team_rows
        )
        team_members: Final = tuple(
            AgentConsumerSpend(
                scope="team_member",
                user_id=row.user_id,
                team_id=row.team_id,
                spend=AgentBudgetRow.model_validate(row, from_attributes=True).for_period(now).spend,
                max_budget=row.max_budget,
                budget_duration=AgentBudgetRow.model_validate(row, from_attributes=True)
                .for_period(now)
                .budget_duration,
            )
            for row in member_rows
        )
        observed_total: Final = max(
            sum(u.spend for u in users),
            sum(t.spend for t in teams),
            sum(m.spend for m in team_members),
        )
        total_spend: Final = (
            max(float(agent_row.spend or 0.0), observed_total) if agent_row is not None else observed_total
        )
        duration: Final[AgentBudgetDuration | None] = (
            "1d"
            if agent_row is not None and agent_row.budget_duration == "1d"
            else (
                "7d"
                if agent_row is not None and agent_row.budget_duration == "7d"
                else ("30d" if agent_row is not None and agent_row.budget_duration == "30d" else None)
            )
        )
        return AgentConsumersResponse(
            agent_id=canonical_id,
            agent_name=agent_row.agent_name if agent_row is not None else None,
            registered=agent_row is not None,
            spend=total_spend,
            max_budget=agent_row.max_budget if agent_row is not None else None,
            budget_duration=duration,
            users=users,
            teams=teams,
            team_members=team_members,
        )

    async def list_team(self, team_id: str) -> tuple[AgentBudget, ...]:
        if getattr(self._db, "litellm_teamagentspend", None) is None:
            return ()
        now: Final = datetime.now(timezone.utc)
        rows: Final = await self._db.litellm_teamagentspend.find_many(
            where={"team_id": team_id}, order={"agent_id": "asc"}
        )
        names: Final = await self._agent_names(frozenset(row.agent_id for row in rows))
        return tuple(
            AgentBudgetRow.model_validate(row, from_attributes=True)
            .for_period(now)
            .model_copy(update={"agent_name": names.get(row.agent_id)})
            for row in rows
        )

    async def list_team_member(self, team_id: str, user_id: str) -> tuple[AgentBudget, ...]:
        if (
            getattr(self._db, "litellm_teammembership", None) is None
            or getattr(self._db, "litellm_teamagentspend", None) is None
        ):
            return ()
        now: Final = datetime.now(timezone.utc)
        membership: Final = await self._db.litellm_teammembership.find_unique(
            where={"user_id_team_id": {"user_id": user_id, "team_id": team_id}},
            include={"agent_spend": True},
        )
        if membership is None:
            return ()
        member_budgets: Final = {
            row.agent_id: AgentBudgetRow.model_validate(row, from_attributes=True).for_period(now)
            for row in membership.agent_spend or ()
        }
        defaults: Final = await self._db.litellm_teamagentspend.find_many(
            where={"team_id": team_id, "default_member_max_budget": {"not": None}}
        )
        default_limits: Final = {row.agent_id: row.default_member_max_budget for row in defaults}
        all_ids: Final = default_limits.keys() | member_budgets.keys()
        names: Final = await self._agent_names(frozenset(all_ids))
        return tuple(
            _member_budget(
                member_budgets.get(agent_id) or AgentBudget(agent_id=agent_id, spend=0, max_budget=None),
                default_limits.get(agent_id),
            ).model_copy(update={"agent_name": names.get(agent_id)})
            for agent_id in sorted(all_ids)
        )

    async def list_user(self, user_id: str) -> tuple[AgentBudget, ...]:
        if getattr(self._db, "litellm_useragentspend", None) is None:
            return ()
        now: Final = datetime.now(timezone.utc)
        rows: Final = await self._db.litellm_useragentspend.find_many(
            where={"user_id": user_id}, order={"agent_id": "asc"}
        )
        names: Final = await self._agent_names(frozenset(row.agent_id for row in rows))
        return tuple(
            AgentBudgetRow.model_validate(row, from_attributes=True)
            .for_period(now)
            .model_copy(update={"agent_name": names.get(row.agent_id)})
            for row in rows
        )

    async def set_team_limit(
        self,
        team_id: str,
        agent_id: str,
        max_budget: float | None,
        default_member_max_budget: float | None = None,
        update_default: bool = False,
        budget_duration: AgentBudgetDuration | None = None,
        update_duration: bool = False,
    ) -> None:
        update: Final = {
            "max_budget": max_budget,
            **({"budget_duration": budget_duration} if update_duration else {}),
            **({"default_member_max_budget": default_member_max_budget} if update_default else {}),
        }
        await self._db.litellm_teamagentspend.upsert(
            where={"team_id_agent_id": {"team_id": team_id, "agent_id": agent_id}},
            data={
                "create": {
                    "agent_id": agent_id,
                    "max_budget": max_budget,
                    "default_member_max_budget": default_member_max_budget,
                    "budget_duration": budget_duration,
                    "team": {"connect": {"team_id": team_id}},
                },
                "update": update,
            },
        )

    async def set_team_member_limit(
        self,
        team_id: str,
        user_id: str,
        agent_id: str,
        max_budget: float | None,
        budget_duration: AgentBudgetDuration | None = None,
        update_duration: bool = False,
    ) -> None:
        update: Final = {
            "max_budget": max_budget,
            **({"budget_duration": budget_duration} if update_duration else {}),
        }
        await self._db.litellm_teammemberagentspend.upsert(
            where={"team_id_user_id_agent_id": {"team_id": team_id, "user_id": user_id, "agent_id": agent_id}},
            data={
                "create": {
                    "agent_id": agent_id,
                    "max_budget": max_budget,
                    "budget_duration": budget_duration,
                    "membership": {"connect": {"user_id_team_id": {"user_id": user_id, "team_id": team_id}}},
                },
                "update": update,
            },
        )

    async def set_user_limit(
        self,
        user_id: str,
        agent_id: str,
        max_budget: float | None,
        budget_duration: AgentBudgetDuration | None = None,
        update_duration: bool = False,
    ) -> None:
        update: Final = {
            "max_budget": max_budget,
            **({"budget_duration": budget_duration} if update_duration else {}),
        }
        await self._db.litellm_useragentspend.upsert(
            where={"user_id_agent_id": {"user_id": user_id, "agent_id": agent_id}},
            data={
                "create": {
                    "agent_id": agent_id,
                    "max_budget": max_budget,
                    "budget_duration": budget_duration,
                    "user": {"connect": {"user_id": user_id}},
                },
                "update": update,
            },
        )

    async def apply_team_agent_max_budget(
        self,
        team_id: str,
        agent_max_budget: Mapping[str, object] | None = None,
        team_member_agent_max_budget: Mapping[str, object] | None = None,
    ) -> None:
        team_caps: Final[Mapping[str, object]] = agent_max_budget or {}
        member_caps: Final[Mapping[str, object]] = team_member_agent_max_budget or {}
        agent_ids: Final = frozenset(team_caps.keys()) | frozenset(member_caps.keys())
        for raw_agent_id in sorted(agent_ids):
            agent_id = raw_agent_id.strip()
            if not agent_id:
                continue
            has_team_cap = raw_agent_id in team_caps
            has_member_default = raw_agent_id in member_caps
            team_cap: float | None = None
            member_default: float | None = None
            duration: AgentBudgetDuration | None = None
            update_duration = False
            if has_team_cap:
                team_cap, duration, update_duration = _parse_budget_entry(team_caps[raw_agent_id])
            if has_member_default:
                member_default, m_dur, m_has_dur = _parse_budget_entry(member_caps[raw_agent_id])
                if m_has_dur and not update_duration:
                    duration, update_duration = m_dur, True
            if has_team_cap:
                await self.set_team_limit(
                    team_id=team_id,
                    agent_id=agent_id,
                    max_budget=team_cap,
                    default_member_max_budget=member_default,
                    update_default=has_member_default,
                    budget_duration=duration,
                    update_duration=update_duration,
                )
            elif has_member_default:
                existing = await self._db.litellm_teamagentspend.find_unique(
                    where={"team_id_agent_id": {"team_id": team_id, "agent_id": agent_id}}
                )
                await self.set_team_limit(
                    team_id=team_id,
                    agent_id=agent_id,
                    max_budget=getattr(existing, "max_budget", None) if existing is not None else None,
                    default_member_max_budget=member_default,
                    update_default=True,
                    budget_duration=duration,
                    update_duration=update_duration,
                )

    async def apply_team_member_agent_max_budget(
        self,
        team_id: str,
        user_id: str,
        agent_max_budget: Mapping[str, object],
    ) -> None:
        for raw_agent_id, raw_entry in agent_max_budget.items():
            agent_id = raw_agent_id.strip()
            if not agent_id:
                continue
            limit, duration, update_duration = _parse_budget_entry(raw_entry)
            await self.set_team_member_limit(
                team_id=team_id,
                user_id=user_id,
                agent_id=agent_id,
                max_budget=limit,
                budget_duration=duration,
                update_duration=update_duration,
            )

    async def apply_user_agent_max_budget(
        self,
        user_id: str,
        agent_max_budget: Mapping[str, object],
    ) -> None:
        for raw_agent_id, raw_entry in agent_max_budget.items():
            agent_id = raw_agent_id.strip()
            if not agent_id:
                continue
            limit, duration, update_duration = _parse_budget_entry(raw_entry)
            await self.set_user_limit(
                user_id=user_id,
                agent_id=agent_id,
                max_budget=limit,
                budget_duration=duration,
                update_duration=update_duration,
            )

    async def check(self, agent_id: str | None, team_id: str | None, user_id: str | None) -> None:
        if not agent_id:
            return
        now: Final = datetime.now(timezone.utc)
        agent_row: Final = await self._resolve_agent(agent_id)
        canonical_agent_id: Final = agent_row.agent_id if agent_row is not None else agent_id
        agent_label: Final = agent_row.agent_name if agent_row is not None else agent_id

        if agent_row is not None and agent_row.max_budget is not None:
            ceiling: Final = AgentBudgetRow.model_validate(agent_row, from_attributes=True).for_period(now)
            await self._check_limit(
                scope="agent",
                team_id=None,
                user_id=None,
                agent_id=canonical_agent_id,
                agent_label=agent_label,
                budget=ceiling,
            )

        if team_id:
            team_row: Final = await self._db.litellm_teamagentspend.find_unique(
                where={"team_id_agent_id": {"team_id": team_id, "agent_id": canonical_agent_id}}
            )
            wildcard_team_row: Final = (
                await self._db.litellm_teamagentspend.find_unique(
                    where={"team_id_agent_id": {"team_id": team_id, "agent_id": WILDCARD_AGENT_ID}}
                )
                if canonical_agent_id != WILDCARD_AGENT_ID
                else None
            )
            team_budget_row: Final = (
                AgentBudgetRow.model_validate(team_row, from_attributes=True) if team_row is not None else None
            )
            wildcard_team_budget: Final = (
                AgentBudgetRow.model_validate(wildcard_team_row, from_attributes=True)
                if wildcard_team_row is not None
                else None
            )
            exact_team_budget: Final = team_budget_row.for_period(now) if team_budget_row is not None else None
            effective_team_budget: Final = _resolve_wildcard_budget(
                exact_team_budget,
                wildcard_team_budget,
                canonical_agent_id,
            )
            if effective_team_budget is not None and effective_team_budget.max_budget is not None:
                await self._check_limit(
                    scope="team_agent",
                    team_id=team_id,
                    user_id=None,
                    agent_id=canonical_agent_id,
                    agent_label=agent_label,
                    budget=effective_team_budget,
                )
            if user_id:
                member_row: Final = await self._db.litellm_teammemberagentspend.find_unique(
                    where={
                        "team_id_user_id_agent_id": {
                            "team_id": team_id,
                            "user_id": user_id,
                            "agent_id": canonical_agent_id,
                        }
                    }
                )
                exact_default: Final = (
                    team_budget_row.default_member_max_budget if team_budget_row is not None else None
                )
                wildcard_default: Final = (
                    wildcard_team_budget.default_member_max_budget if wildcard_team_budget is not None else None
                )
                default_limit: Final = exact_default if exact_default is not None else wildcard_default
                if member_row is not None or default_limit is not None:
                    base: Final = (
                        AgentBudgetRow.model_validate(member_row, from_attributes=True).for_period(now)
                        if member_row is not None
                        else AgentBudget(agent_id=canonical_agent_id, spend=0.0, max_budget=None)
                    )
                    await self._check_limit(
                        scope="team_member_agent",
                        team_id=team_id,
                        user_id=user_id,
                        agent_id=canonical_agent_id,
                        agent_label=agent_label,
                        budget=_member_budget(base, default_limit),
                    )

        if user_id:
            user_row: Final = await self._db.litellm_useragentspend.find_unique(
                where={"user_id_agent_id": {"user_id": user_id, "agent_id": canonical_agent_id}}
            )
            exact_user_budget: Final = (
                AgentBudgetRow.model_validate(user_row, from_attributes=True).for_period(now)
                if user_row is not None
                else None
            )
            wildcard_user_row: Final = (
                await self._db.litellm_useragentspend.find_unique(
                    where={"user_id_agent_id": {"user_id": user_id, "agent_id": WILDCARD_AGENT_ID}}
                )
                if (exact_user_budget is None or exact_user_budget.max_budget is None)
                and canonical_agent_id != WILDCARD_AGENT_ID
                else None
            )
            wildcard_user_budget: Final = (
                AgentBudgetRow.model_validate(wildcard_user_row, from_attributes=True)
                if wildcard_user_row is not None
                else None
            )
            effective_user_budget: Final = _resolve_wildcard_budget(
                exact_user_budget,
                wildcard_user_budget,
                canonical_agent_id,
            )
            if effective_user_budget is not None and effective_user_budget.max_budget is not None:
                await self._check_limit(
                    scope="user_agent",
                    team_id=None,
                    user_id=user_id,
                    agent_id=canonical_agent_id,
                    agent_label=agent_label,
                    budget=effective_user_budget,
                )

    async def _check_limit(
        self,
        scope: Literal["agent", "team_agent", "team_member_agent", "user_agent"],
        team_id: str | None,
        user_id: str | None,
        agent_id: str,
        agent_label: str,
        budget: AgentBudget | None,
    ) -> None:
        if budget is None or budget.max_budget is None:
            return
        counter: Final = agent_budget_counter(
            scope=scope,
            team_id=team_id,
            user_id=user_id,
            agent_id=agent_id,
            duration=budget.budget_duration,
            reset_at=budget.budget_reset_at,
        )
        spend: Final = await _read_counter(
            counter_key=counter,
            fallback_spend=budget.spend,
        )
        if spend >= budget.max_budget:
            scope_text: Final = {
                "agent": "",
                "team_agent": " for team",
                "team_member_agent": " for team member",
                "user_agent": " for user",
            }[scope]
            raise BudgetExceededError(
                current_cost=spend,
                max_budget=budget.max_budget,
                message=f"Budget exceeded for agent {agent_label}{scope_text}.",
                entity_type=scope,
                entity_id=agent_id,
            )

    async def record_spend(
        self,
        agent_id: str | None,
        team_id: str | None,
        user_id: str | None,
        spend: float | None,
    ) -> None:
        if not agent_id or spend is None or spend <= 0:
            return
        now: Final = datetime.now(timezone.utc)
        agent_row: Final = await self._resolve_agent(agent_id)
        canonical_agent_id: Final = agent_row.agent_id if agent_row is not None else agent_id

        if agent_row is not None:
            await self._record_agent_window_spend(agent_row, spend, now)

        if team_id:
            await self._record_team_agent_spend(team_id, canonical_agent_id, spend, now)
            if user_id:
                await self._record_team_member_agent_spend(team_id, user_id, canonical_agent_id, spend, now)

        if user_id:
            await self._record_user_agent_spend(user_id, canonical_agent_id, spend, now)

    async def _record_agent_window_spend(
        self, agent_row: "prisma_models.LiteLLM_AgentsTable", spend: float, now: datetime
    ) -> None:
        row: Final = AgentBudgetRow.model_validate(agent_row, from_attributes=True)
        budget: Final = row.for_period(now)
        await _increment_counter(
            self.prisma,
            agent_budget_counter(
                "agent", None, None, agent_row.agent_id, budget.budget_duration, budget.budget_reset_at
            ),
            spend,
        )
        if budget.budget_duration is not None and budget.budget_reset_at is not None:
            same_window: Final = row.window_end == budget.budget_reset_at
            await self._db.litellm_agentstable.update(
                where={"agent_id": agent_row.agent_id},
                data={
                    "window_spend": {"increment": spend} if same_window else spend,
                    "window_end": budget.budget_reset_at,
                },
            )

    async def _record_team_agent_spend(self, team_id: str, agent_id: str, spend: float, now: datetime) -> None:
        try:
            existing: Final = await self._db.litellm_teamagentspend.find_unique(
                where={"team_id_agent_id": {"team_id": team_id, "agent_id": agent_id}}
            )
            if existing is None:
                await self._db.litellm_teamagentspend.create(
                    data={
                        "agent_id": agent_id,
                        "spend": spend,
                        "team": {"connect": {"team_id": team_id}},
                    }
                )
                await _increment_counter(
                    self.prisma, agent_budget_counter("team_agent", team_id, None, agent_id), spend
                )
                return
            row: Final = AgentBudgetRow.model_validate(existing, from_attributes=True)
            budget: Final = row.for_period(now)
            update_data: Final[Mapping[str, object]] = (
                {
                    "spend": {"increment": spend},
                    "window_spend": {"increment": spend} if row.window_end == budget.budget_reset_at else spend,
                    "window_end": budget.budget_reset_at,
                }
                if budget.budget_duration is not None and budget.budget_reset_at is not None
                else {"spend": {"increment": spend}}
            )
            await self._db.litellm_teamagentspend.update(
                where={"team_id_agent_id": {"team_id": team_id, "agent_id": agent_id}},
                data=update_data,
            )
            await _increment_counter(
                self.prisma,
                agent_budget_counter(
                    "team_agent", team_id, None, agent_id, budget.budget_duration, budget.budget_reset_at
                ),
                spend,
            )
        except Exception:  # noqa: BLE001  # missing team FK must not break core spend logging
            verbose_proxy_logger.warning(
                "Skipping team agent spend write for team=%s agent=%s", team_id, agent_id, exc_info=True
            )

    async def _record_team_member_agent_spend(
        self, team_id: str, user_id: str, agent_id: str, spend: float, now: datetime
    ) -> None:
        try:
            existing: Final = await self._db.litellm_teammemberagentspend.find_unique(
                where={"team_id_user_id_agent_id": {"team_id": team_id, "user_id": user_id, "agent_id": agent_id}}
            )
            if existing is None:
                await self._db.litellm_teammemberagentspend.create(
                    data={
                        "agent_id": agent_id,
                        "spend": spend,
                        "membership": {"connect": {"user_id_team_id": {"user_id": user_id, "team_id": team_id}}},
                    }
                )
                await _increment_counter(
                    self.prisma, agent_budget_counter("team_member_agent", team_id, user_id, agent_id), spend
                )
                return
            row: Final = AgentBudgetRow.model_validate(existing, from_attributes=True)
            budget: Final = row.for_period(now)
            update_data: Final[Mapping[str, object]] = (
                {
                    "spend": {"increment": spend},
                    "window_spend": {"increment": spend} if row.window_end == budget.budget_reset_at else spend,
                    "window_end": budget.budget_reset_at,
                }
                if budget.budget_duration is not None and budget.budget_reset_at is not None
                else {"spend": {"increment": spend}}
            )
            await self._db.litellm_teammemberagentspend.update(
                where={"team_id_user_id_agent_id": {"team_id": team_id, "user_id": user_id, "agent_id": agent_id}},
                data=update_data,
            )
            await _increment_counter(
                self.prisma,
                agent_budget_counter(
                    "team_member_agent", team_id, user_id, agent_id, budget.budget_duration, budget.budget_reset_at
                ),
                spend,
            )
        except Exception:  # noqa: BLE001  # missing membership FK must not break core spend logging
            verbose_proxy_logger.warning(
                "Skipping team member agent spend write for team=%s user=%s agent=%s",
                team_id,
                user_id,
                agent_id,
                exc_info=True,
            )

    async def _record_user_agent_spend(self, user_id: str, agent_id: str, spend: float, now: datetime) -> None:
        try:
            existing: Final = await self._db.litellm_useragentspend.find_unique(
                where={"user_id_agent_id": {"user_id": user_id, "agent_id": agent_id}}
            )
            if existing is None:
                await self._db.litellm_useragentspend.create(
                    data={
                        "agent_id": agent_id,
                        "spend": spend,
                        "user": {"connect": {"user_id": user_id}},
                    }
                )
                await _increment_counter(
                    self.prisma, agent_budget_counter("user_agent", None, user_id, agent_id), spend
                )
                return
            row: Final = AgentBudgetRow.model_validate(existing, from_attributes=True)
            budget: Final = row.for_period(now)
            update_data: Final[Mapping[str, object]] = (
                {
                    "spend": {"increment": spend},
                    "window_spend": {"increment": spend} if row.window_end == budget.budget_reset_at else spend,
                    "window_end": budget.budget_reset_at,
                }
                if budget.budget_duration is not None and budget.budget_reset_at is not None
                else {"spend": {"increment": spend}}
            )
            await self._db.litellm_useragentspend.update(
                where={"user_id_agent_id": {"user_id": user_id, "agent_id": agent_id}},
                data=update_data,
            )
            await _increment_counter(
                self.prisma,
                agent_budget_counter(
                    "user_agent", None, user_id, agent_id, budget.budget_duration, budget.budget_reset_at
                ),
                spend,
            )
        except Exception:  # noqa: BLE001  # missing user FK must not break core spend logging
            verbose_proxy_logger.warning(
                "Skipping user agent spend write for user=%s agent=%s", user_id, agent_id, exc_info=True
            )
