from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Final, Literal, TypeAlias
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.prisma_protocols import TableActions, TransactionDatabase
from litellm.repositories.table_repositories import PrismaTableRepository

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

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


class BudgetRow(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    budget_id: str
    max_budget: float | None = None
    soft_budget: float | None = None
    max_parallel_requests: int | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    tpd_limit: int | None = None
    model_max_budget: JsonValue = None
    model_tpm_limit: JsonValue = None
    model_rpm_limit: JsonValue = None
    budget_duration: str | None = None
    budget_reset_at: datetime | None = None
    budget_limits: JsonValue = None
    cap_policy: str | None = None
    allowed_models: tuple[str, ...] = ()


class EntityRow(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    spend: float
    max_budget: float | None = None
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

    async def approve_budget(
        self,
        db: "PrismaTransaction",
        row: EntityRow,
        requested_budget_id: str,
        actor: str,
        *,
        new_max_budget: float | None = None,
    ) -> str:
        requested: Final = await load_budget_row(db, requested_budget_id)
        target_budget: Final = (
            await _clone_budget_with_max(db, requested, new_max_budget, actor)
            if new_max_budget is not None and new_max_budget != requested.max_budget
            else requested
        )

        current_cap: Final = await _current_max_budget(db, self.type, row)
        if target_budget.max_budget is not None:
            _require_increase(current_cap, target_budget.max_budget)

        table, where = self.table(db)
        match self.type:
            case "team_member":
                team_id, user_id = parse_team_member_id(self.id)
                await _update_entity(
                    table,
                    {"user_id": user_id, "team_id": team_id, "budget_id": row.budget_id},
                    {"budget_id": target_budget.budget_id},
                )
            case "organization":
                await _update_entity(
                    table,
                    {**where, "budget_id": row.budget_id},
                    {"budget_id": target_budget.budget_id},
                )
            case "key":
                await _update_entity(
                    table,
                    {**where, "budget_id": row.budget_id, "max_budget": row.max_budget},
                    {"budget_id": target_budget.budget_id, "max_budget": None},
                )
            case "user" | "team":
                updates: Final = _inline_budget_updates(target_budget)
                await _update_entity(table, {**where, "max_budget": row.max_budget}, updates)
        return target_budget.budget_id


async def load_budget_row(db: "PrismaTransaction", budget_id: str) -> BudgetRow:
    raw: Final = await db.litellm_budgettable.find_unique(where={"budget_id": budget_id})
    if raw is None:
        raise HTTPException(404, "Requested budget not found")
    return BudgetRow.model_validate(raw)


async def create_requested_budget(
    db: "PrismaTransaction",
    max_budget: float,
    actor: str,
    *,
    base_budget_id: str | None = None,
) -> BudgetRow:
    if base_budget_id is not None:
        raw_base: Final = await db.litellm_budgettable.find_unique(where={"budget_id": base_budget_id})
        if raw_base is not None:
            return await _clone_budget_with_max(db, BudgetRow.model_validate(raw_base), max_budget, actor)
    budget_id: Final = str(uuid4())
    created: Final = await db.litellm_budgettable.create(
        data={
            "budget_id": budget_id,
            "max_budget": max_budget,
            "created_by": actor,
            "updated_by": actor,
        }
    )
    return BudgetRow.model_validate(created)


async def _clone_budget_with_max(
    db: "PrismaTransaction", source: BudgetRow, max_budget: float, actor: str
) -> BudgetRow:
    budget_id: Final = str(uuid4())
    data: Final = {
        "budget_id": budget_id,
        "max_budget": max_budget,
        "soft_budget": source.soft_budget,
        "max_parallel_requests": source.max_parallel_requests,
        "tpm_limit": source.tpm_limit,
        "rpm_limit": source.rpm_limit,
        "tpd_limit": source.tpd_limit,
        "model_max_budget": source.model_max_budget,
        "model_tpm_limit": source.model_tpm_limit,
        "model_rpm_limit": source.model_rpm_limit,
        "budget_duration": source.budget_duration,
        "budget_reset_at": source.budget_reset_at,
        "budget_limits": source.budget_limits,
        "cap_policy": source.cap_policy,
        "allowed_models": list(source.allowed_models),
        "created_by": actor,
        "updated_by": actor,
    }
    created: Final = await db.litellm_budgettable.create(data={k: v for k, v in data.items() if v is not None})
    return BudgetRow.model_validate(created)


async def _current_max_budget(db: "PrismaTransaction", entity_type: EntityType, row: EntityRow) -> float | None:
    if row.budget_id is not None and (entity_type in ("team_member", "organization") or row.max_budget is None):
        linked: Final = await db.litellm_budgettable.find_unique(where={"budget_id": row.budget_id})
        if linked is not None:
            return BudgetRow.model_validate(linked).max_budget
    return row.max_budget


def _inline_budget_updates(budget: BudgetRow) -> Mapping[str, object]:
    optional: Final[Mapping[str, object]] = {
        "rpm_limit": budget.rpm_limit,
        "tpm_limit": budget.tpm_limit,
        "budget_duration": budget.budget_duration,
        "budget_reset_at": budget.budget_reset_at,
        "model_max_budget": budget.model_max_budget,
    }
    return {"max_budget": budget.max_budget, **{k: v for k, v in optional.items() if v is not None}}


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
    *,
    extra_budget_ids: frozenset[str] = frozenset(),
) -> tuple[Mapping[Entity, tuple[float | None, float]], Mapping[str, float | None]]:
    groups: Final[tuple[tuple[_SimpleEntityType, frozenset[str]], ...]] = tuple(
        (entity_type, frozenset(entity.id for entity in entities if entity.type == entity_type))
        for entity_type in _SIMPLE_ENTITY_TYPES
    )
    batches: Final = tuple([await _load_entity_rows(db, entity_type, ids) for entity_type, ids in groups if ids])
    rows: Final = tuple(chain.from_iterable((*batches, await _load_membership_rows(db, entities))))
    budget_ids: Final = frozenset(row.budget_id for _, row in rows if row.budget_id is not None) | extra_budget_ids
    caps: Final = await load_budget_max_budgets(db, budget_ids)
    figures: Final = {entity: (_resolve_current_cap(entity.type, row, caps), row.spend) for entity, row in rows}
    return figures, caps


async def _update_entity(table: TableActions[object], where: Mapping[str, object], data: Mapping[str, object]) -> None:
    if await table.update_many(where=where, data=data) != 1:
        raise HTTPException(409, "Budget entity changed during review")


def _require_increase(current: float | None, requested: float) -> None:
    if current is not None and requested <= current:
        raise HTTPException(409, "Entity budget is already at or above the requested cap")
