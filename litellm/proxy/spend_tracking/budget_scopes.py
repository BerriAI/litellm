import re
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Final, Literal, Protocol
from urllib.parse import quote, unquote

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.duration_parser import get_budget_window_start
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy.common_utils.timezone_utils import BudgetResetSettings, compute_budget_reset_at

if TYPE_CHECKING:
    from litellm.proxy.spend_tracking.budget_reservation import BudgetCounter

_DURATION: Final = re.compile(r"(?:[1-9][0-9]{0,2}[dw]|(?:1|12)mo)")
_FIELDS: Final = frozenset(("team_id", "org_id", "user_id", "ai_tool"))


class ScopeMatch(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    team_id: tuple[str, ...]
    ai_tool: tuple[str, ...]
    org_id: tuple[str, ...] | None = None
    user_id: tuple[str, ...] | None = None

    def anchor(self) -> tuple[Literal["team", "org"], str]:
        if self.org_id:
            return "org", self.org_id[0]
        return "team", self.team_id[0]


def scope_match_error(match: Mapping[str, tuple[str, ...]]) -> str | None:
    unsupported: Final = match.keys() - _FIELDS
    if unsupported:
        return f"Unsupported budget scope dimensions: {', '.join(sorted(unsupported))}. Use team_id, ai_tool, org_id, or user_id."
    if not match.get("team_id") or not match.get("ai_tool"):
        return "Budget scopes require team_id and ai_tool."
    if any(not values or not all(value.strip() for value in values) for values in match.values()):
        return "Each scope dimension must have at least one non-empty value."
    anchor_values: Final = match.get("org_id") or match["team_id"]
    if len(frozenset(anchor_values)) != 1:
        return "The scope anchor must identify one organization or one team."
    return None


def valid_scope_duration(duration: str) -> bool:
    return _DURATION.fullmatch(duration) is not None


def scope_window(duration: str, now: datetime) -> tuple[date, date]:
    if duration.endswith(("d", "w")) and duration not in ("1d", "7d", "1w", "30d"):
        days: Final = int(duration[:-1]) * (7 if duration.endswith("w") else 1)
        today: Final = now.astimezone(timezone.utc).date()
        start: Final = today - timedelta(days=(today - date(1970, 1, 1)).days % days)
        return start, start + timedelta(days=days)
    end: Final = compute_budget_reset_at(duration, BudgetResetSettings(), now)
    return get_budget_window_start(duration, end, timezone_str="UTC").date(), end.date()


class ScopePolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope_id: str
    budget_id: str
    match: ScopeMatch
    group_by: tuple[Literal["user_id"], ...]
    max_budget: float
    budget_duration: str


class ScopeCounter(BaseModel):
    model_config = ConfigDict(frozen=True)

    counter_key: str
    entity_id: str
    max_budget: float
    window_duration: str
    window_start: datetime
    reset_at: datetime

    def for_accounting(self) -> "BudgetCounter":
        from litellm.proxy.spend_tracking.budget_reservation import BudgetCounter

        return BudgetCounter(
            counter_key=self.counter_key,
            entity_type="scope",
            entity_id=self.entity_id,
            max_budget=self.max_budget,
            fallback_spend=0.0,
            window_duration=self.window_duration,
            window_start=self.window_start,
            reset_at=self.reset_at,
        )


def scope_accounting_counters(kwargs: Mapping[str, object]) -> tuple["BudgetCounter", ...]:
    from litellm.proxy._types import UserAPIKeyAuth

    params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
    for name in ("litellm_metadata", "metadata"):
        metadata = as_str_mapping(params.get(name))
        auth = metadata.get("user_api_key_auth") if metadata is not None else None
        if isinstance(auth, UserAPIKeyAuth):
            return tuple(counter.for_accounting() for counter in auth.budget_scope_counters)
    return ()


def matching_scopes(
    scopes: Sequence[ScopePolicy],
    team_id: str,
    org_id: str | None,
    user_id: str | None,
    tool: str,
) -> tuple[ScopePolicy, ...]:
    matching: Final = tuple(scope for scope in scopes if _matches(scope, team_id, org_id, user_id, tool))
    overrides: Final = frozenset(
        _scope_dimensions(scope) for scope in matching if scope.match.user_id and not scope.group_by
    )
    return tuple(scope for scope in matching if not scope.group_by or _scope_dimensions(scope) not in overrides)


def _matches(scope: ScopePolicy, team_id: str, org_id: str | None, user_id: str | None, tool: str) -> bool:
    match: Final = scope.match
    return (
        team_id in match.team_id
        and tool in match.ai_tool
        and (match.org_id is None or org_id in match.org_id)
        and (match.user_id is None or user_id in match.user_id)
        and (not scope.group_by or bool(user_id))
    )


def _scope_dimensions(scope: ScopePolicy) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    return (frozenset(scope.match.team_id), frozenset(scope.match.org_id or ()), frozenset(scope.match.ai_tool))


class ScopeDatabase(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


class ScopeClient(Protocol):
    @property
    def writer_db(self) -> ScopeDatabase: ...


class ToolSpend(BaseModel):
    model_config = ConfigDict(frozen=True)

    ai_tool: str
    user_id: str
    spend: float
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_tokens: int


_SCOPES: Final = TypeAdapter(tuple[ScopePolicy, ...])
_SPEND: Final = TypeAdapter(tuple[ToolSpend, ...])

SCOPE_SELECT: Final = """
SELECT s.scope_id, s.budget_id, s.match, s.group_by, b.max_budget, b.budget_duration
FROM "LiteLLM_BudgetScope" s JOIN "LiteLLM_BudgetTable" b ON b.budget_id = s.budget_id
"""


def scope_counters(
    scopes: Sequence[ScopePolicy],
    team_id: str,
    org_id: str | None,
    user_id: str | None,
    tool: str,
    now: datetime,
) -> tuple[ScopeCounter, ...]:
    def counter(policy: ScopePolicy) -> ScopeCounter:
        start, end = scope_window(policy.budget_duration, now)
        group: Final = quote(user_id, safe="") if policy.group_by and user_id else ""
        entity: Final = f"{policy.scope_id}:{group}"
        return ScopeCounter(
            counter_key=f"spend:scope:{entity}:{policy.budget_duration}@{start.isoformat()}",
            entity_id=entity,
            max_budget=policy.max_budget,
            window_duration=policy.budget_duration,
            window_start=datetime(start.year, start.month, start.day, tzinfo=timezone.utc),
            reset_at=datetime(end.year, end.month, end.day, tzinfo=timezone.utc),
        )

    return tuple(map(counter, matching_scopes(scopes, team_id, org_id, user_id, tool)))


async def read_scope_counter(counter: ScopeCounter) -> float:
    from fastapi import HTTPException

    from litellm.proxy.proxy_server import read_spend_counter_cache_value, spend_counter_store
    from litellm.proxy.spend_tracking.spend_counter_batch import active_spend_counter_batch

    spend, authoritative = await read_spend_counter_cache_value(counter.counter_key)
    if spend is not None and (authoritative or not spend_counter_store.has_redis):
        return spend
    try:
        seed: Final = await daily_scope_counter_spend(counter.entity_id, counter.window_duration, counter.window_start)
        seeded: Final = await spend_counter_store.seed(counter.counter_key, seed, increment_if_lost=False)
    except Exception as error:
        raise HTTPException(status_code=503, detail="Budget scope spend is unavailable.") from error
    batch: Final = active_spend_counter_batch()
    if batch is not None:
        batch.record(counter.counter_key, seeded)
    return seeded


async def daily_scope_counter_spend(entity_id: str, duration: str, window_start: datetime) -> float:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise RuntimeError("Budget scope database is unavailable")
    db: Final = prisma_client.writer_db
    scope_id, _, group = entity_id.partition(":")
    row_rows: Final = await db.query_raw(SCOPE_SELECT + " WHERE s.scope_id = $1", scope_id)
    row: Final = row_rows[0] if row_rows else None
    if row is None:
        raise RuntimeError("Budget scope no longer exists")
    policy: Final = ScopePolicy.model_validate(row)
    _, end = scope_window(duration, window_start)
    rows: Final = await scope_spend(db, policy, start=window_start.date(), end=end, user_id=unquote(group) or None)
    return sum(row.spend for row in rows)


async def load_team_scopes(client: ScopeClient, team_id: str, org_id: str | None) -> tuple[ScopePolicy, ...]:
    rows: Final = await client.writer_db.query_raw(
        SCOPE_SELECT
        + """
        WHERE (s.anchor_type = 'team' AND s.anchor_id = $1)
           OR (s.anchor_type = 'org' AND s.anchor_id = $2 AND (s.match->'team_id') ? $1)
        """,
        team_id,
        org_id,
    )
    return _SCOPES.validate_python(rows)


async def load_budget_scopes(client: ScopeClient, budget_id: str) -> tuple[ScopePolicy, ...]:
    rows: Final = await client.writer_db.query_raw(SCOPE_SELECT + " WHERE s.budget_id = $1", budget_id)
    return _SCOPES.validate_python(rows)


async def delete_team_scopes(client: ScopeClient, team_ids: Sequence[str]) -> None:
    """A deleted team's scopes can never match again; a scope names exactly one team."""
    await client.writer_db.query_raw(
        """DELETE FROM "LiteLLM_BudgetScope" WHERE match->'team_id'->>0 = ANY($1::text[]) RETURNING scope_id""",
        list(team_ids),
    )


async def tool_spend(
    db: ScopeDatabase,
    *,
    start: date,
    end: date,
    team_ids: tuple[str, ...] | None = None,
    org_id: str | None = None,
    user_ids: tuple[str, ...] | None = None,
    ai_tools: tuple[str, ...] | None = None,
    excluded_users: tuple[str, ...] = (),
) -> tuple[ToolSpend, ...]:
    rows: Final = await db.query_raw(
        """
        SELECT d.ai_tool, d.user_id, SUM(d.spend) AS spend,
            SUM(d.api_requests)::bigint AS total_requests,
            SUM(d.successful_requests)::bigint AS successful_requests,
            SUM(d.failed_requests)::bigint AS failed_requests,
            SUM(d.prompt_tokens + d.completion_tokens)::bigint AS total_tokens
        FROM "LiteLLM_DailyTeamSpend" d
        WHERE d.date >= $1 AND d.date < $2 AND d.ai_tool <> ''
          AND ($3::jsonb IS NULL OR $3::jsonb ? d.team_id)
          AND ($4::text IS NULL OR EXISTS (
              SELECT 1 FROM "LiteLLM_TeamTable" t WHERE t.team_id = d.team_id AND t.organization_id = $4
          ))
          AND ($5::jsonb IS NULL OR $5::jsonb ? d.user_id)
          AND ($6::jsonb IS NULL OR $6::jsonb ? d.ai_tool)
          AND NOT ($7::jsonb ? d.user_id)
        GROUP BY d.ai_tool, d.user_id
        """,
        start.isoformat(),
        end.isoformat(),
        None if team_ids is None else safe_dumps(team_ids),
        org_id,
        None if user_ids is None else safe_dumps(user_ids),
        None if ai_tools is None else safe_dumps(ai_tools),
        safe_dumps(excluded_users),
    )
    return _SPEND.validate_python(rows)


async def scope_spend(
    db: ScopeDatabase,
    policy: ScopePolicy,
    *,
    start: date,
    end: date,
    user_id: str | None = None,
    excluded_users: tuple[str, ...] = (),
) -> tuple[ToolSpend, ...]:
    return await tool_spend(
        db,
        start=start,
        end=end,
        team_ids=policy.match.team_id,
        org_id=policy.match.org_id[0] if policy.match.org_id else None,
        user_ids=(user_id,) if user_id is not None else policy.match.user_id,
        ai_tools=policy.match.ai_tool,
        excluded_users=excluded_users,
    )
