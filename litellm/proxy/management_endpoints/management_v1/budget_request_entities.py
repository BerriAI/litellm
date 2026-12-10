from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Final, Literal, TypeAlias
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.models.budget import LiteLLM_BudgetTable
from litellm.models.team_membership import LiteLLM_TeamMembership
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import LitellmUserRoles, ModelAccessDeniedProxyException, SpecialModelNames, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (
    can_user_call_model,
    check_model_access_helper,
    resolve_effective_team_member_budget,
)
from litellm.proxy.common_utils.model_listing_utils import alias_map
from litellm.proxy.db.db_span import db_span
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.prisma_protocols import TableActions, TransactionDatabase
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.router_strategy.auto_router.auto_router_model_naming import classify_strategy_router_model
from litellm.utils import get_utc_datetime

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.router import Router

EntityType: TypeAlias = Literal["user", "team", "team_member", "organization", "key"]
_SimpleEntityType: TypeAlias = Literal["user", "team", "organization", "key"]
_SIMPLE_ENTITY_TYPES: Final[tuple[_SimpleEntityType, ...]] = ("user", "team", "organization", "key")
_ENTITY_ID: Final = TypeAdapter(str)


def parse_team_member_id(entity_id: str) -> tuple[str, str]:
    """Parse a `team_member` entity ID formatted as `<team_id>:<user_id>`."""
    team_id, sep, user_id = entity_id.partition(":")
    if not sep or not team_id.strip() or not user_id.strip():
        raise HTTPException(400, "team_member entity_id must be formatted as '<team_id>:<user_id>'")
    return team_id.strip(), user_id.strip()


class _ModelOwner(BaseModel):
    model_config = ConfigDict(frozen=True)

    team_id: str | None = None
    team_public_model_name: str | None = None
    blocked: bool | None = None


class _ModelParams(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str


class _ModelTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_name: str
    model_info: _ModelOwner = _ModelOwner()
    litellm_params: _ModelParams


class EntityRow(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    max_budget: float | None = None
    models: tuple[str, ...] = ()
    aliases: object = None
    spend: float
    budget_id: str | None = None
    user_id: str | None = None
    team_id: str | None = None
    team_alias: str | None = None
    organization_id: str | None = None
    metadata: Mapping[str, object] | None = None
    rollover_credit: float | None = None


class _TeamMembershipRepository(PrismaTableRepository[object]):
    table_name = "litellm_teammembership"


def _entity_table(db: "PrismaTransaction", entity_type: _SimpleEntityType) -> tuple[TableActions[object], str]:
    match entity_type:
        case "user":
            return db.litellm_usertable, "user_id"
        case "team":
            return db.litellm_teamtable, "team_id"
        case "organization":
            return db.litellm_organizationtable, "organization_id"
        case "key":
            return db.litellm_verificationtoken, "token"


@dataclass(frozen=True, slots=True)
class Entity:
    type: EntityType
    id: str

    def table(self, db: "PrismaTransaction") -> tuple[TableActions[object], Mapping[str, object]]:
        if self.type == "team_member":
            team_id, user_id = parse_team_member_id(self.id)
            return _TeamMembershipRepository(TransactionDatabase(db)).table, {
                "user_id_team_id": {"user_id": user_id, "team_id": team_id}
            }
        table, key = _entity_table(db, self.type)
        return table, {key: self.id}

    def _budget_update_where(self, where: Mapping[str, object], row: EntityRow) -> Mapping[str, object]:
        if self.type == "team_member":
            team_id, user_id = parse_team_member_id(self.id)
            return {"team_id": team_id, "user_id": user_id, "budget_id": row.budget_id}
        if self.type == "key":
            return {**where, "budget_id": row.budget_id, "max_budget": row.max_budget}
        return {**where, "budget_id": row.budget_id}

    async def load(self, db: "PrismaTransaction") -> EntityRow:
        table, where = self.table(db)
        row: Final = await table.find_unique(where=where)
        if row is None:
            raise HTTPException(404, "Budget entity not found")
        return EntityRow.model_validate(row)

    def authorize_submission(self, caller: UserAPIKeyAuth) -> None:
        if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
            return
        own_match: Final = self._matches_caller(caller)
        if not own_match or caller.user_role in (
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        ):
            raise HTTPException(403, "You can only request an increase for your own budget entity")

    def _matches_caller(self, caller: UserAPIKeyAuth) -> bool:
        if self.type == "team_member":
            team_id, user_id = parse_team_member_id(self.id)
            return caller.team_id == team_id and caller.user_id == user_id
        own_id: Final = {
            "user": caller.user_id,
            "team": caller.team_id,
            "organization": caller.org_id,
            "key": caller.token,
        }[self.type]
        return self.id == own_id

    def cache_keys(self, row: EntityRow) -> tuple[str, ...]:
        match self.type:
            case "team":
                return (
                    AuthObject.team(self.id).key,
                    *((AuthObject.team_alias(row.team_alias).key,) if row.team_alias else ()),
                )
            case "team_member":
                team_id, user_id = parse_team_member_id(self.id)
                return (
                    AuthObject.team_membership(team_id=team_id, user_id=user_id).key,
                    AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id).key,
                )
            case "organization":
                return (
                    AuthObject.org(self.id).key,
                    AuthObject.org_with_budget(self.id).key,
                    AuthObject.org_with_budget_last_known(self.id).key,
                )
            case "key":
                return (AuthObject.virtual_key(self.id).key,)
            case "user":
                return (AuthObject.user(self.id).key,)

    async def approve_budget(self, db: "PrismaTransaction", row: EntityRow, maximum: float | None, actor: str) -> None:
        table, where = self.table(db)
        caps: Final = await _load_request_caps(db, ((self, row),), lock=True, check_unlimited=maximum is None)
        cap: Final = caps[self]
        require_budget_increase(cap.current, maximum)
        if self.type == "organization" and cap.source_id is None:
            raise HTTPException(409, "Organization does not have a linked budget")
        if cap.source_id is not None:
            budget_id: Final = await _copy_budget(
                db,
                cap.source_id,
                maximum,
                actor,
                clear_rollover=cap.clear_rollover,
                for_team_member=self.type == "team_member",
            )
            await _update_entity(table, self._budget_update_where(where, row), {"budget_id": budget_id})
        elif self.type == "team_member":
            created_id: Final = str(uuid4())
            await db.litellm_budgettable.create(
                data={"budget_id": created_id, "max_budget": maximum, "created_by": actor, "updated_by": actor}
            )
            await _update_entity(table, self._budget_update_where(where, row), {"budget_id": created_id})
        elif self.type == "key" and maximum is None and row.budget_id is not None:
            dedicated_id: Final = await _copy_budget(db, row.budget_id, None, actor)
            await _update_entity(
                table,
                self._budget_update_where(where, row),
                {"max_budget": None, "budget_id": dedicated_id},
            )
        else:
            cap_where: Final = (
                self._budget_update_where(where, row) if self.type == "key" else {**where, "max_budget": row.max_budget}
            )
            await _update_entity(table, cap_where, {"max_budget": maximum})

    async def assign_autorouter(
        self, db: "PrismaTransaction", row: EntityRow, router: "Router | None", model: str
    ) -> None:
        if self.type == "team_member":
            raise HTTPException(400, "Autorouter assignment is not supported for team_member entities")
        if self.type == "user" and SpecialModelNames.no_default_models.value in row.models:
            raise HTTPException(400, "Autorouter assignment requires default model access for the user")
        team_id: Final = row.team_id if self.type in ("team", "key") else None
        _validate_autorouter(router, model, team_id)
        if self.type == "key" and alias_map(row.aliases).get(model, model) != model:
            raise HTTPException(403, "A key alias redirects the requested Autorouter model")
        if self.type == "key" and team_id is None and row.user_id is not None:
            owner: Final = await Entity("user", row.user_id).load(db)
            try:
                await can_user_call_model(
                    model,
                    router,
                    LiteLLM_UserTable(user_id=row.user_id, models=list(owner.models)),
                    key_model_aliases=alias_map(row.aliases),
                )
            except ModelAccessDeniedProxyException as exc:
                raise HTTPException(403, "Autorouter is not allowed by the key owner") from exc
        team: Final = await Entity("team", team_id).load(db) if self.type == "key" and team_id else None
        org_id: Final = (
            None
            if self.type == "organization"
            else row.organization_id or (team.organization_id if team is not None else None)
        )
        org: Final = await Entity("organization", org_id).load(db) if org_id else None
        for parent in (team, org):
            if parent is not None and not check_model_access_helper(
                model=model, llm_router=router, models=list(parent.models), team_id=team_id
            ):
                raise HTTPException(403, "Autorouter is not allowed by the entity's parent")
        if row.models and model not in row.models:
            table, where = self.table(db)
            await _update_entity(table, {**where, "models": {"equals": row.models}}, {"models": (*row.models, model)})


def _validate_autorouter(router: "Router | None", model: str, team_id: str | None) -> None:
    if router is None:
        raise HTTPException(404, "Autorouter deployment not found")
    registry: Final = router.registry()
    team_owned: Final = team_id is not None and (team_id, model) in registry.index("team_model")
    deployments: Final = (
        registry.deployments(model, source="all", team_id=team_id)
        if team_owned
        else registry.deployments(model, source="named") or ()
    )
    targets: Final = (_ModelTarget.model_validate(item) for item in deployments)
    available: Final = tuple(target for target in targets if _is_available(target, model, team_id))
    if not available:
        raise HTTPException(404, "Autorouter deployment not found for this entity")
    if not all(classify_strategy_router_model(target.litellm_params.model) for target in available):
        raise HTTPException(400, "The model must be an Autorouter deployment")


def _is_available(target: _ModelTarget, model: str, team_id: str | None) -> bool:
    info: Final = target.model_info
    return (
        info.team_id in (None, team_id)
        and not info.blocked
        and model in (target.model_name, info.team_public_model_name)
    )


def _cap_budget_id(entity_type: EntityType, row: EntityRow) -> str | None:
    if entity_type in ("organization", "team_member") or (entity_type == "key" and row.max_budget is None):
        return row.budget_id
    return None


async def _load_budgets(
    db: "PrismaTransaction", budget_ids: frozenset[str], *, lock: bool = False
) -> Mapping[str, LiteLLM_BudgetTable]:
    if not budget_ids:
        return {}
    if lock:
        for budget_id in sorted(budget_ids):
            async with db_span("get_data", "LiteLLM_BudgetTable"):
                await db.query_first(
                    'SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE budget_id = $1 FOR UPDATE', budget_id
                )
    rows: Final = await db.litellm_budgettable.find_many(
        where={"budget_id": {"in": sorted(budget_ids)}}  # bounded-ok: callers bound requests to page_size <= 200
    )
    return {budget.budget_id: LiteLLM_BudgetTable.model_validate(budget, from_attributes=True) for budget in rows}


async def _load_entity_rows(
    db: "PrismaTransaction", entity_type: _SimpleEntityType, entity_ids: frozenset[str]
) -> tuple[tuple[Entity, EntityRow], ...]:
    table, key = _entity_table(db, entity_type)
    rows: Final = await table.find_many(
        where={key: {"in": sorted(entity_ids)}}  # bounded-ok: callers bound entities to page_size <= 200
    )
    return tuple(
        (Entity(entity_type, _ENTITY_ID.validate_python(getattr(row, key, None))), EntityRow.model_validate(row))
        for row in rows
    )


async def _load_membership_rows(
    db: "PrismaTransaction", entities: tuple[Entity, ...]
) -> tuple[tuple[Entity, EntityRow], ...]:
    pairs: Final = {entity: parse_team_member_id(entity.id) for entity in entities if entity.type == "team_member"}
    if not pairs:
        return ()
    table: Final = _TeamMembershipRepository(TransactionDatabase(db)).table
    rows: Final = await table.find_many(
        where={"OR": [{"team_id": team_id, "user_id": user_id} for team_id, user_id in frozenset(pairs.values())]}
    )
    members: Final = tuple(EntityRow.model_validate(row) for row in rows)
    by_pair: Final = {(row.team_id, row.user_id): row for row in members}
    return tuple((entity, by_pair[pair]) for entity, pair in pairs.items() if pair in by_pair)


async def load_current_budget_figures(
    db: "PrismaTransaction",
    entities: tuple[Entity, ...],
) -> Mapping[Entity, tuple[float | None, float]]:
    groups: Final[tuple[tuple[_SimpleEntityType, frozenset[str]], ...]] = tuple(
        (entity_type, frozenset(entity.id for entity in entities if entity.type == entity_type))
        for entity_type in _SIMPLE_ENTITY_TYPES
    )
    batches: Final = tuple([await _load_entity_rows(db, entity_type, ids) for entity_type, ids in groups if ids])
    rows: Final = tuple(chain.from_iterable((*batches, await _load_membership_rows(db, entities))))
    caps: Final = await _load_request_caps(db, rows)
    return {entity: (caps[entity].current, row.spend) for entity, row in rows}


@dataclass(frozen=True)
class _RequestCap:
    current: float | None
    source_id: str | None
    clear_rollover: bool = False


async def _load_request_caps(
    db: "PrismaTransaction",
    rows: tuple[tuple[Entity, EntityRow], ...],
    *,
    lock: bool = False,
    check_unlimited: bool = False,
) -> Mapping[Entity, _RequestCap]:
    linked_ids: Final = frozenset(
        budget_id for entity, row in rows if (budget_id := _cap_budget_id(entity.type, row)) is not None
    )
    linked: Final = await _load_budgets(db, linked_ids, lock=lock)
    inherited_team_ids: Final = frozenset(
        row.team_id
        for entity, row in rows
        if entity.type == "team_member"
        and row.team_id is not None
        and (
            check_unlimited
            or row.budget_id is None
            or row.budget_id not in linked
            or linked[row.budget_id].max_budget is None
        )
    )
    teams: Final = await _load_entity_rows(db, "team", inherited_team_ids) if inherited_team_ids else ()
    default_ids: Final = {
        entity.id: default_id
        for entity, team in teams
        if isinstance(default_id := (team.metadata or {}).get("team_member_budget_id"), str)
    }
    budgets: Final = {**linked, **await _load_budgets(db, frozenset(default_ids.values()) - linked_ids, lock=lock)}
    now: Final = get_utc_datetime()
    return {
        entity: _request_cap(entity.type, row, budgets, default_ids.get(row.team_id or ""), now, check_unlimited)
        for entity, row in rows
    }


def _request_cap(
    entity_type: EntityType,
    row: EntityRow,
    budgets: Mapping[str, LiteLLM_BudgetTable],
    default_id: str | None,
    now: datetime,
    check_unlimited: bool,
) -> _RequestCap:
    budget_id: Final = _cap_budget_id(entity_type, row)
    budget: Final = budgets.get(budget_id) if budget_id is not None else None
    if entity_type == "team_member":
        default: Final = budgets.get(default_id) if default_id is not None else None
        if check_unlimited and default is not None:
            raise HTTPException(
                400,
                "unlimited is not available for team members whose team has a default budget; approve a finite amount",
            )
        cap: Final = _member_request_cap(row, budget, default, now)
        if budget is not None:
            return _RequestCap(cap, budget_id, clear_rollover=budget.max_budget is None)
        if default is not None:
            return _RequestCap(cap, default_id, clear_rollover=True)
        return _RequestCap(cap, None)
    if entity_type == "organization" or budget_id is not None:
        return _RequestCap(budget.max_budget if budget is not None else None, budget_id)
    return _RequestCap(row.max_budget, None)


def _member_request_cap(
    row: EntityRow, budget: LiteLLM_BudgetTable | None, default: LiteLLM_BudgetTable | None, now: datetime
) -> float | None:
    membership: Final = LiteLLM_TeamMembership(
        user_id=row.user_id or "",
        team_id=row.team_id or "",
        rollover_credit=row.rollover_credit,
        litellm_budget_table=budget,
    )
    effective: Final = resolve_effective_team_member_budget(budget, default, now, membership)
    if effective is None:
        return None
    if budget is not None and budget.max_budget is not None:
        return budget.max_budget
    default_cap: Final = default.max_budget if default is not None else None
    return default_cap if default_cap is not None and default_cap > 0 else effective


async def _update_entity(table: TableActions[object], where: Mapping[str, object], data: Mapping[str, object]) -> None:
    if await table.update_many(where=where, data=data) != 1:
        raise HTTPException(409, "Budget entity changed during review")


def require_budget_increase(current: float | None, requested: float | None) -> None:
    if requested is not None and current is None:
        raise HTTPException(409, "Entity already has an unlimited budget")
    if requested is not None and current is not None and requested <= current:
        raise HTTPException(409, "Entity budget is already at or above the requested cap")


async def _copy_budget(
    db: "PrismaTransaction",
    budget_id: str,
    maximum: float | None,
    actor: str,
    *,
    clear_rollover: bool = False,
    for_team_member: bool = False,
) -> str:
    dedicated_id: Final = str(uuid4())
    async with db_span("create", "LiteLLM_BudgetTable"):
        copied: Final = await db.execute_raw(
            """
            INSERT INTO "LiteLLM_BudgetTable"
            SELECT (jsonb_populate_record(b, jsonb_build_object(
                'budget_id', $2::text, 'max_budget', $3::double precision,
                'created_by', $4::text, 'updated_by', $4::text,
                'created_at', CURRENT_TIMESTAMP, 'updated_at', CURRENT_TIMESTAMP,
                'temp_budget_increase', CASE WHEN $6::boolean THEN NULL ELSE b.temp_budget_increase END,
                'temp_budget_expiry', CASE WHEN $6::boolean THEN NULL ELSE b.temp_budget_expiry END,
                'rollover_max_budget', CASE WHEN $5::boolean THEN NULL ELSE b.rollover_max_budget END
            ))).*
            FROM "LiteLLM_BudgetTable" b WHERE budget_id = $1
            """,
            budget_id,
            dedicated_id,
            maximum,
            actor,
            clear_rollover,
            for_team_member,
        )
    if copied != 1:
        raise HTTPException(404, "Linked budget not found")
    return dedicated_id
