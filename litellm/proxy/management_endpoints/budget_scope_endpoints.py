import math
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from itertools import chain
from typing import Annotated, Final, Literal, TypeAlias
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.spend_tracking.budget_scopes import (
    SCOPE_SELECT,
    ScopeMatch,
    ScopePolicy,
    scope_match_error,
    scope_spend,
    scope_window,
    valid_scope_duration,
)
from litellm.redis.stores.auth_cache import AuthObject

router: Final = APIRouter(prefix="/budget/scope", tags=["budget management"])


def _admin(identity: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> str:
    if identity.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can manage budget scopes.")
    return identity.user_id or "proxy_admin"


_Admin: TypeAlias = Annotated[str, Depends(_admin)]


def _db() -> PrismaWrapper:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=503, detail="Budget scope database is unavailable.")
    return prisma_client.writer_db


class ScopeChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    match: Mapping[str, tuple[str, ...]] | None = None
    group_by: tuple[str, ...] | None = None
    budget_id: str | None = None
    max_budget: float | None = None
    budget_duration: str | None = None


class ScopeUpdate(ScopeChange):
    scope_id: str


class ScopeDelete(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope_ids: tuple[str, ...]


class ScopeView(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope_id: str
    budget_id: str
    match: ScopeMatch
    group_by: tuple[Literal["user_id"], ...]
    max_budget: float
    budget_duration: str
    spend: float
    by_user: Mapping[str, float]
    resets_at: str


async def evict_scope_teams(matches: Iterable[ScopeMatch]) -> None:
    from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
    from litellm.proxy.proxy_server import user_api_key_cache

    await evict_and_broadcast(
        tuple(AuthObject.team(team_id).key for team_id in set(chain.from_iterable(match.team_id for match in matches))),
        user_api_key_cache,
    )


def _validate_match(match: Mapping[str, tuple[str, ...]]) -> ScopeMatch:
    problem: Final = scope_match_error(match)
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    return ScopeMatch.model_validate(match)


async def _require_owner(match: ScopeMatch) -> None:
    team_rows: Final = await _db().query_raw(
        'SELECT organization_id FROM "LiteLLM_TeamTable" WHERE team_id = $1', match.team_id[0]
    )
    team: Final = team_rows[0] if team_rows else None
    if team is None or len(match.team_id) != 1:
        raise HTTPException(status_code=404, detail="Budget scopes require one existing team.")
    if match.org_id and team.get("organization_id") != match.org_id[0]:
        raise HTTPException(status_code=400, detail="The team does not belong to the scope's organization.")


def _group_by(group_by: tuple[str, ...], scope: ScopeMatch) -> tuple[str, ...]:
    if group_by not in ((), ("user_id",)) or (group_by and scope.user_id is not None):
        raise HTTPException(status_code=400, detail="Use group_by [] or ['user_id'] without a user_id filter.")
    return group_by


def validate_scope_limit(max_budget: float | None, duration: str | None) -> None:
    if max_budget is None or not math.isfinite(max_budget) or max_budget <= 0:
        raise HTTPException(status_code=400, detail="Budget scopes require a positive, finite max_budget.")
    if duration is None or not valid_scope_duration(duration):
        raise HTTPException(status_code=400, detail="Budget scope duration must use whole UTC days, weeks, or months.")


async def _get(scope_id: str) -> ScopePolicy:
    row_rows: Final = await _db().query_raw(SCOPE_SELECT + " WHERE s.scope_id = $1", scope_id)
    row: Final = row_rows[0] if row_rows else None
    if row is None:
        raise HTTPException(status_code=404, detail="Budget scope not found.")
    return ScopePolicy.model_validate(row)


async def _view(policy: ScopePolicy) -> ScopeView:
    start, end = scope_window(policy.budget_duration, datetime.now(timezone.utc))
    rows: Final = await scope_spend(_db(), policy, start=start, end=end)
    users: Final = frozenset(row.user_id for row in rows if row.user_id)
    return ScopeView(
        scope_id=policy.scope_id,
        budget_id=policy.budget_id,
        match=policy.match,
        group_by=policy.group_by,
        max_budget=policy.max_budget,
        budget_duration=policy.budget_duration,
        spend=sum(row.spend for row in rows),
        by_user={user: sum(row.spend for row in rows if row.user_id == user) for user in sorted(users)}
        if policy.group_by
        else {},
        resets_at=end.isoformat(),
    )


@router.post("/new")
async def create_scope(data: ScopeChange, actor: _Admin) -> ScopeView:
    """Create an AI-tool budget scope for a team or its members."""
    match: Final = _validate_match(data.match or {})
    group: Final = _group_by(data.group_by or (), match)
    await _require_owner(match)
    anchor_type, anchor_id = match.anchor()
    scope_id: Final = str(uuid4())
    budget_id: Final = data.budget_id or str(uuid4())
    db: Final = _db()
    async with db.tx() as tx:
        if data.budget_id is None:
            validate_scope_limit(data.max_budget, data.budget_duration)
            await tx.execute_raw(
                'INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, budget_duration, created_by, updated_by, updated_at) '
                "VALUES ($1, $2, $3, $4, $4, CURRENT_TIMESTAMP)",
                budget_id,
                data.max_budget,
                data.budget_duration,
                actor,
            )
        else:
            if data.max_budget is not None or data.budget_duration is not None:
                raise HTTPException(status_code=400, detail="Provide budget_id or limit fields, not both.")
            budget: Final = await tx.litellm_budgettable.find_unique(where={"budget_id": budget_id})
            if budget is None:
                raise HTTPException(status_code=404, detail="Budget not found.")
            validate_scope_limit(budget.max_budget, budget.budget_duration)
        await tx.execute_raw(
            'INSERT INTO "LiteLLM_BudgetScope" (scope_id, budget_id, anchor_type, anchor_id, match, group_by, created_by, updated_by) '
            "VALUES ($1, $2, $3, $4, $5::jsonb, ARRAY(SELECT jsonb_array_elements_text($6::jsonb)), $7, $7)",
            scope_id,
            budget_id,
            anchor_type,
            anchor_id,
            match.model_dump_json(exclude_none=True),
            safe_dumps(group),
            actor,
        )
    await evict_scope_teams((match,))
    return await _view(await _get(scope_id))


@router.post("/update")
async def update_scope(data: ScopeUpdate, actor: _Admin) -> ScopeView:
    """Update a scope's request match, grouping, or limit. Limit fields change the linked budget,
    so every scope sharing that budget gets the new limit. Changing the match or grouping returns
    the scope under a new scope_id."""
    current: Final = await _get(data.scope_id)
    match: Final = current.match if data.match is None else _validate_match(data.match)
    group: Final = _group_by(current.group_by if data.group_by is None else data.group_by, match)
    budget_id: Final = data.budget_id or current.budget_id
    if data.match is not None:
        await _require_owner(match)
    anchor_type, anchor_id = match.anchor()
    # Counters are keyed by scope_id, so a scope that now matches different requests gets a new id
    # and its counters are rebuilt from daily spend instead of carrying the old match's spend.
    rematched: Final = match != current.match or tuple(group) != tuple(current.group_by)
    scope_id: Final = str(uuid4()) if rematched else data.scope_id
    db: Final = _db()
    changes_limit: Final = data.max_budget is not None or data.budget_duration is not None
    if changes_limit and data.budget_id is not None:
        raise HTTPException(status_code=400, detail="Provide budget_id or limit fields, not both.")
    async with db.tx() as tx:
        budget: Final = await tx.litellm_budgettable.find_unique(where={"budget_id": budget_id})
        if budget is None:
            raise HTTPException(status_code=404, detail="Budget not found.")
        limit: Final = budget.max_budget if data.max_budget is None else data.max_budget
        duration: Final = budget.budget_duration if data.budget_duration is None else data.budget_duration
        validate_scope_limit(limit, duration)
        if changes_limit:
            await tx.execute_raw(
                'UPDATE "LiteLLM_BudgetTable" SET max_budget = $2, budget_duration = $3, updated_by = $4, '
                "updated_at = CURRENT_TIMESTAMP WHERE budget_id = $1",
                budget_id,
                limit,
                duration,
                actor,
            )
        await tx.execute_raw(
            'UPDATE "LiteLLM_BudgetScope" SET budget_id = $2, anchor_type = $3, anchor_id = $4, match = $5::jsonb, '
            "group_by = ARRAY(SELECT jsonb_array_elements_text($6::jsonb)), updated_by = $7, scope_id = $8, "
            "updated_at = CURRENT_TIMESTAMP WHERE scope_id = $1",
            data.scope_id,
            budget_id,
            anchor_type,
            anchor_id,
            match.model_dump_json(exclude_none=True),
            safe_dumps(group),
            actor,
            scope_id,
        )
    sharing: Final = await db.query_raw(SCOPE_SELECT + " WHERE s.budget_id = $1", budget_id) if changes_limit else ()
    await evict_scope_teams((current.match, match, *(ScopePolicy.model_validate(row).match for row in sharing)))
    return await _view(await _get(scope_id))


@router.post("/delete")
async def delete_scopes(data: ScopeDelete, _actor: _Admin) -> int:
    """Delete the selected budget scopes without deleting their budgets."""
    rows: Final = await _db().query_raw(
        'DELETE FROM "LiteLLM_BudgetScope" WHERE $1::jsonb ? scope_id RETURNING match',
        safe_dumps(data.scope_ids),
    )
    matches: Final = tuple(ScopeMatch.model_validate(row["match"]) for row in rows)
    await evict_scope_teams(matches)
    return len(rows)


@router.get("/list")
async def list_scopes(_actor: _Admin, team_id: str | None = None, org_id: str | None = None) -> tuple[ScopeView, ...]:
    """List budget scopes with current-window spend, optionally for one team or organization."""
    rows: Final = await _db().query_raw(
        SCOPE_SELECT
        + """
        WHERE ($1::text IS NULL OR (s.match->'team_id') ? $1)
          AND ($2::text IS NULL OR (s.anchor_type = 'org' AND s.anchor_id = $2))
        ORDER BY s.created_at, s.scope_id
        """,
        team_id,
        org_id,
    )
    return tuple([await _view(ScopePolicy.model_validate(row)) for row in rows])


@router.get("/info")
async def scope_info(scope_id: str, _actor: _Admin) -> ScopeView:
    """Read a scope's limit and spend for the current UTC budget window."""
    return await _view(await _get(scope_id))
