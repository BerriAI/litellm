import math
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from itertools import chain
from typing import Annotated, Final, Literal, TypeAlias
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.spend_tracking.budget_scopes import (
    ScopeMatch,
    ScopePolicy,
    scope_window,
    valid_scope_duration,
    validated_scope_match,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.budget_scope_repository import BudgetScopeRepository, TeamNotFound
from litellm.repositories.user_repository import UserRepository

router: Final = APIRouter(prefix="/budget/scope", tags=["budget management"])


def _admin(identity: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> str:
    if identity.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can manage budget scopes.")
    return identity.user_id or "proxy_admin"


_Admin: TypeAlias = Annotated[str, Depends(_admin)]


async def _budget_limit(budget_id: str) -> tuple[float | None, str | None]:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=503, detail="Budget scope database is unavailable.")
    budget: Final = await BudgetRepository(prisma_client).find_by_id(budget_id)
    if budget is None:
        raise HTTPException(status_code=404, detail="Budget not found.")
    return budget.max_budget, budget.budget_duration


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

    scoped: Final = tuple(matches)
    teams: Final = frozenset(chain.from_iterable(match.team_id or () for match in scoped))
    users: Final = frozenset(chain.from_iterable(match.user_id or () for match in scoped if match.team_id is None))
    await evict_and_broadcast(
        (
            *(AuthObject.team(team_id).key for team_id in teams),
            *(AuthObject.user_budget_scopes(user_id).key for user_id in users),
        ),
        user_api_key_cache,
    )


def _validate_match(match: Mapping[str, tuple[str, ...]]) -> ScopeMatch:
    try:
        return validated_scope_match(match)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


async def _require_owner(match: ScopeMatch) -> None:
    if match.team_id is None:
        await _require_user(match.user_id[0] if match.user_id else "")
        return
    try:
        organization: Final = await BudgetScopeRepository().team_organization(match.team_id[0])
    except TeamNotFound as error:
        raise HTTPException(status_code=404, detail="Budget scopes require one existing team.") from error
    if len(match.team_id) != 1:
        raise HTTPException(status_code=404, detail="Budget scopes require one existing team.")
    if match.org_id and organization != match.org_id[0]:
        raise HTTPException(status_code=400, detail="The team does not belong to the scope's organization.")


async def _require_user(user_id: str) -> None:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=503, detail="Budget scope database is unavailable.")
    if await UserRepository(prisma_client).find_by_id(user_id) is None:
        raise HTTPException(status_code=404, detail="A budget scope without a team requires one existing user.")


def _per_member(group_by: tuple[str, ...], scope: ScopeMatch) -> bool:
    if group_by not in ((), ("user_id",)) or (group_by and scope.user_id is not None):
        raise HTTPException(status_code=400, detail="Use group_by [] or ['user_id'] without a user_id filter.")
    return bool(group_by)


def validate_scope_limit(max_budget: float | None, duration: str | None) -> tuple[float, str]:
    if max_budget is None or not math.isfinite(max_budget) or max_budget <= 0:
        raise HTTPException(status_code=400, detail="Budget scopes require a positive, finite max_budget.")
    if duration is None or not valid_scope_duration(duration):
        raise HTTPException(status_code=400, detail="Budget scope duration must use whole UTC days, weeks, or months.")
    return max_budget, duration


async def _get(scope_id: str) -> ScopePolicy:
    policy: Final = await BudgetScopeRepository().find(scope_id)
    if policy is None:
        raise HTTPException(status_code=404, detail="Budget scope not found.")
    return policy


async def _view(policy: ScopePolicy) -> ScopeView:
    start, end = scope_window(policy.budget_duration, datetime.now(timezone.utc))
    rows: Final = await BudgetScopeRepository().scope_spend(policy, start=start, end=end)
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
    """Create a budget scope for a team, its members, or one user's keys with no team, optionally limited to AI tools."""
    match: Final = _validate_match(data.match or {})
    per_member: Final = _per_member(data.group_by or (), match)
    await _require_owner(match)
    scope_id: Final = str(uuid4())
    if data.budget_id is None:
        new_budget: Final = validate_scope_limit(data.max_budget, data.budget_duration)
        await BudgetScopeRepository().create(
            scope_id, str(uuid4()), match, per_member=per_member, actor=actor, new_budget=new_budget
        )
    else:
        if data.max_budget is not None or data.budget_duration is not None:
            raise HTTPException(status_code=400, detail="Provide budget_id or limit fields, not both.")
        validate_scope_limit(*await _budget_limit(data.budget_id))
        await BudgetScopeRepository().create(scope_id, data.budget_id, match, per_member=per_member, actor=actor)
    await evict_scope_teams((match,))
    return await _view(await _get(scope_id))


@router.post("/update")
async def update_scope(data: ScopeUpdate, actor: _Admin) -> ScopeView:
    """Update a scope's request match, grouping, or limit. Limit fields change the linked budget,
    so every scope sharing that budget gets the new limit. Changing the match or grouping returns
    the scope under a new scope_id."""
    current: Final = await _get(data.scope_id)
    match: Final = current.match if data.match is None else _validate_match(data.match)
    per_member: Final = _per_member(current.group_by if data.group_by is None else data.group_by, match)
    budget_id: Final = data.budget_id or current.budget_id
    if data.match is not None:
        await _require_owner(match)
    # Counters are keyed by scope_id, so a scope that now matches different requests gets a new id
    # and its counters are rebuilt from daily spend instead of carrying the old match's spend.
    rematched: Final = match != current.match or per_member != bool(current.group_by)
    scope_id: Final = str(uuid4()) if rematched else data.scope_id
    changes_limit: Final = data.max_budget is not None or data.budget_duration is not None
    if changes_limit and data.budget_id is not None:
        raise HTTPException(status_code=400, detail="Provide budget_id or limit fields, not both.")
    stored_limit, stored_duration = await _budget_limit(budget_id)
    limit: Final = validate_scope_limit(
        stored_limit if data.max_budget is None else data.max_budget,
        stored_duration if data.budget_duration is None else data.budget_duration,
    )
    repository: Final = BudgetScopeRepository()
    replaced: Final = await repository.replace(
        data.scope_id,
        new_scope_id=scope_id,
        budget_id=budget_id,
        match=match,
        per_member=per_member,
        actor=actor,
        budget_limit=limit if changes_limit else None,
    )
    if not replaced:
        raise HTTPException(status_code=404, detail="Budget scope not found.")
    sharing: Final = await repository.for_budget(budget_id) if changes_limit else ()
    await evict_scope_teams((current.match, match, *(scope.match for scope in sharing)))
    return await _view(await _get(scope_id))


@router.post("/delete")
async def delete_scopes(data: ScopeDelete, _actor: _Admin) -> int:
    """Delete the selected budget scopes without deleting their budgets."""
    matches: Final = await BudgetScopeRepository().delete(data.scope_ids)
    await evict_scope_teams(matches)
    return len(matches)


@router.get("/list")
async def list_scopes(_actor: _Admin, team_id: str | None = None, org_id: str | None = None) -> tuple[ScopeView, ...]:
    """List budget scopes with current-window spend, optionally for one team or organization."""
    scopes: Final = await BudgetScopeRepository().filtered(team_id, org_id)
    return tuple([await _view(scope) for scope in scopes])


@router.get("/info")
async def scope_info(scope_id: str, _actor: _Admin) -> ScopeView:
    """Read a scope's limit and spend for the current UTC budget window."""
    return await _view(await _get(scope_id))
