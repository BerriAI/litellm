from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import check_model_access_helper
from litellm.proxy.db.db_span import db_span
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.prisma_protocols import TableActions, TransactionDatabase
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.router_strategy.auto_router.auto_router_model_naming import classify_strategy_router_model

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


_BUDGET_RELATIONS: Final = (
    "scopes",
    "apps",
    "app_groups",
    "app_group_org_budgets",
    "app_default_tiers",
    "app_default_members",
    "app_org_tiers",
    "app_org_budgets",
    "app_member_budgets",
    "app_org_overrides",
    "app_org_members",
    "app_member_overrides",
    "customer_organization_defaults",
    "customer_organizations",
    "customer_teams",
    "customer_members",
    "customer_member_overrides",
    "customer_team_overrides",
    "organization",
    "projects",
    "keys",
    "end_users",
    "tags",
    "model_access_groups",
    "team_membership",
    "organization_membership",
)
_BUDGET_INCLUDES: Final = MappingProxyType({name: {"take": 2} for name in _BUDGET_RELATIONS})
_REFERENCES: Final = TypeAdapter(Mapping[str, Sequence[object]])


class _ModelOwner(BaseModel):
    model_config = ConfigDict(frozen=True)

    team_id: str | None = None


class _ModelParams(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str


class _ModelTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_info: _ModelOwner = _ModelOwner()
    litellm_params: _ModelParams
    blocked: bool | None = None


class EntityRow(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    max_budget: float | None = None
    models: tuple[str, ...] = ()
    spend: float
    budget_id: str | None = None
    user_id: str | None = None
    team_id: str | None = None
    team_alias: str | None = None
    organization_id: str | None = None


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
        if self.type == "team_member":
            team_id, user_id = parse_team_member_id(self.id)
            where = {"team_id": team_id, "user_id": user_id}
        linked_id: Final = _cap_budget_id(self.type, row)
        if linked_id is not None:
            budget_id: Final = await _increase_linked_budget(
                db, linked_id, maximum, actor, always_copy=self.type == "team_member"
            )
            if budget_id != linked_id:
                await _update_entity(table, {**where, "budget_id": linked_id}, {"budget_id": budget_id})
        elif self.type in ("team_member", "organization"):
            created_id: Final = str(uuid4())
            await db.litellm_budgettable.create(
                data={"budget_id": created_id, "max_budget": maximum, "created_by": actor, "updated_by": actor}
            )
            await _update_entity(table, {**where, "budget_id": None}, {"budget_id": created_id})
        elif self.type == "key" and maximum is None and row.budget_id is not None:
            dedicated_id: Final = await _copy_budget(db, row.budget_id, None, actor)
            await _update_entity(
                table,
                {**where, "max_budget": row.max_budget, "budget_id": row.budget_id},
                {"max_budget": None, "budget_id": dedicated_id},
            )
        else:
            _require_increase(row.max_budget, maximum)
            await _update_entity(table, {**where, "max_budget": row.max_budget}, {"max_budget": maximum})

    async def assign_autorouter(
        self, db: "PrismaTransaction", row: EntityRow, router: "Router | None", model: str
    ) -> None:
        if self.type == "team_member":
            raise HTTPException(400, "Autorouter assignment is not supported for team_member entities")
        team_id: Final = row.team_id if self.type in ("team", "key") else None
        _validate_autorouter(router, model, team_id)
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
    team_model: Final = registry.resolve(model, kind="team_model", team_id=team_id) if team_id else None
    deployments: Final = registry.deployments(team_model or model, source="named") or ()
    targets: Final = (_ModelTarget.model_validate(item) for item in deployments)
    available: Final = tuple(target for target in targets if _is_available(target, team_id))
    if not available:
        raise HTTPException(404, "Autorouter deployment not found for this entity")
    if not all(classify_strategy_router_model(target.litellm_params.model) for target in available):
        raise HTTPException(400, "The model must be an Autorouter deployment")


def _is_available(model: _ModelTarget, team_id: str | None) -> bool:
    return model.model_info.team_id in (None, team_id) and not model.blocked


def _cap_budget_id(entity_type: EntityType, row: EntityRow) -> str | None:
    if entity_type in ("organization", "team_member") or (entity_type == "key" and row.max_budget is None):
        return row.budget_id
    return None


async def load_budget_max_budgets(db: "PrismaTransaction", budget_ids: frozenset[str]) -> Mapping[str, float | None]:
    if not budget_ids:
        return {}
    rows: Final = await db.litellm_budgettable.find_many(
        where={"budget_id": {"in": sorted(budget_ids)}}  # bounded-ok: callers bound requests to page_size <= 200
    )
    return {budget.budget_id: budget.max_budget for budget in rows}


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


def _resolve_current_cap(entity_type: EntityType, row: EntityRow, caps: Mapping[str, float | None]) -> float | None:
    if row.budget_id is not None and (entity_type in ("team_member", "organization") or row.max_budget is None):
        return caps.get(row.budget_id)
    return row.max_budget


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
    rows_with_linked_caps: Final = tuple((entity, row, _cap_budget_id(entity.type, row)) for entity, row in rows)
    budget_ids: Final = frozenset(budget_id for _, _, budget_id in rows_with_linked_caps if budget_id is not None)
    caps: Final = await load_budget_max_budgets(db, budget_ids)
    return {
        entity: (row.max_budget if budget_id is None else caps.get(budget_id), row.spend)
        for entity, row, budget_id in rows_with_linked_caps
    }


async def _update_entity(table: TableActions[object], where: Mapping[str, object], data: Mapping[str, object]) -> None:
    if await table.update_many(where=where, data=data) != 1:
        raise HTTPException(409, "Budget entity changed during review")


def _require_increase(current: float | None, requested: float | None) -> None:
    if current is not None and requested is not None and requested <= current:
        raise HTTPException(409, "Entity budget is already at or above the requested cap")


async def _increase_linked_budget(
    db: "PrismaTransaction",
    budget_id: str,
    maximum: float | None,
    actor: str,
    *,
    always_copy: bool = False,
) -> str:
    async with db_span("get_data", "LiteLLM_BudgetTable"):
        await db.query_first('SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE budget_id = $1 FOR UPDATE', budget_id)
    budget: Final = await db.litellm_budgettable.find_unique(where={"budget_id": budget_id}, include=_BUDGET_INCLUDES)
    if budget is None:
        raise HTTPException(404, "Linked budget not found")
    _require_increase(budget.max_budget, maximum)
    if always_copy:
        return await _copy_budget(db, budget_id, maximum, actor)
    references: Final = _REFERENCES.validate_python(
        budget.model_dump(include=set(_BUDGET_RELATIONS), exclude_none=True)
    )
    if sum(len(rows) for rows in references.values()) > 1:
        return await _copy_budget(db, budget_id, maximum, actor)
    await db.litellm_budgettable.update(
        where={"budget_id": budget_id},
        data={"max_budget": maximum, "updated_by": actor},
    )
    return budget_id


async def _copy_budget(db: "PrismaTransaction", budget_id: str, maximum: float | None, actor: str) -> str:
    dedicated_id: Final = str(uuid4())
    async with db_span("create", "LiteLLM_BudgetTable"):
        copied: Final = await db.execute_raw(
            """
            INSERT INTO "LiteLLM_BudgetTable"
            SELECT (jsonb_populate_record(b, jsonb_build_object(
                'budget_id', $2::text, 'max_budget', $3::double precision,
                'created_by', $4::text, 'updated_by', $4::text,
                'created_at', CURRENT_TIMESTAMP, 'updated_at', CURRENT_TIMESTAMP
            ))).*
            FROM "LiteLLM_BudgetTable" b WHERE budget_id = $1
            """,
            budget_id,
            dedicated_id,
            maximum,
            actor,
        )
    if copied != 1:
        raise HTTPException(404, "Linked budget not found")
    return dedicated_id
