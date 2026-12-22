import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Protocol,
    cast,  # noqa: TID251  # generated Prisma clients need a structural protocol boundary
)

from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import LiteralString

from litellm.proxy.management_helpers.customer_hierarchy import BUDGET_REFERENCE_FIELDS
from litellm.proxy.management_helpers.utils import budget_is_named_outside_its_relations
from litellm.repositories.base_repository import record_to_dict
from litellm.repositories.prisma_protocols import TableActions

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

_BUDGET_ROW: Final = TypeAdapter(dict[str, object])
_JSON_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_HOLDER_ROWS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_UNCOPIED_BUDGET_COLUMNS: Final = frozenset(
    {"budget_id", "name", "created_at", "updated_at", "created_by", "updated_by", "budget_reset_count"}
)
_LOCK_HOLDER_SQL: Final[Mapping[str, LiteralString]] = MappingProxyType(
    {
        "end_users": 'SELECT budget_id FROM "LiteLLM_EndUserTable" WHERE user_id = $1 FOR UPDATE',
        "tags": 'SELECT budget_id FROM "LiteLLM_TagTable" WHERE tag_name = $1 FOR UPDATE',
        "model_access_groups": 'SELECT budget_id FROM "LiteLLM_ModelAccessGroupBudgetTable" WHERE access_group_name = $1 FOR UPDATE',
        "organization": 'SELECT budget_id FROM "LiteLLM_OrganizationTable" WHERE organization_id = $1 FOR UPDATE',
        "keys": 'SELECT budget_id FROM "LiteLLM_VerificationToken" WHERE token = $1 FOR UPDATE',
    }
)


# The customer and key tables can be huge. Reading them in budget_id order keeps Postgres on the budget_id index, where a
# plan cached for a budget many rows share would scan the whole table for one only its holder uses. Two rows are enough,
# since at most one of them is the holder.
_BUDGET_REFERENCE_SQL: Final[Mapping[str, LiteralString]] = MappingProxyType(
    {
        "end_users": (
            'SELECT 1 FROM (SELECT budget_id, user_id FROM "LiteLLM_EndUserTable" WHERE budget_id >= $1 '
            "ORDER BY budget_id LIMIT 2) customers WHERE budget_id = $1"
        ),
        "keys": (
            'SELECT 1 FROM (SELECT budget_id, token FROM "LiteLLM_VerificationToken" WHERE budget_id >= $1 '
            "ORDER BY budget_id LIMIT 2) keys WHERE budget_id = $1"
        ),
        "customer_members": 'SELECT 1 FROM "LiteLLM_CustomerMemberTable" WHERE budget_id = $1',
        "customer_teams": 'SELECT 1 FROM "LiteLLM_CustomerTeamTable" WHERE budget_id = $1',
        "organization": 'SELECT 1 FROM "LiteLLM_OrganizationTable" WHERE budget_id = $1',
        "projects": 'SELECT 1 FROM "LiteLLM_ProjectTable" WHERE budget_id = $1',
        "tags": 'SELECT 1 FROM "LiteLLM_TagTable" WHERE budget_id = $1',
        "model_access_groups": 'SELECT 1 FROM "LiteLLM_ModelAccessGroupBudgetTable" WHERE budget_id = $1',
        "customer_organizations": 'SELECT 1 FROM "LiteLLM_CustomerOrganizationTable" WHERE budget_id = $1',
        "customer_organization_defaults": 'SELECT 1 FROM "LiteLLM_CustomerOrganizationTable" WHERE default_budget_template_id = $1',
        "app_groups": 'SELECT 1 FROM "LiteLLM_AppGroupTable" WHERE budget_id = $1',
        "app_group_org_budgets": 'SELECT 1 FROM "LiteLLM_AppGroupCustomerOrgTable" WHERE budget_id = $1',
        "apps": 'SELECT 1 FROM "LiteLLM_AppTable" WHERE budget_id = $1',
        "app_default_tiers": 'SELECT 1 FROM "LiteLLM_AppTable" WHERE default_tier_budget_id = $1',
        "app_default_members": 'SELECT 1 FROM "LiteLLM_AppTable" WHERE default_customer_member_budget_id = $1',
        "app_org_budgets": 'SELECT 1 FROM "LiteLLM_AppCustomerOrgTable" WHERE budget_id = $1',
        "app_org_tiers": 'SELECT 1 FROM "LiteLLM_AppCustomerOrgTable" WHERE tier_budget_id = $1',
        "app_org_overrides": 'SELECT 1 FROM "LiteLLM_AppCustomerOrgTable" WHERE budget_override_id = $1',
        "app_org_members": 'SELECT 1 FROM "LiteLLM_AppCustomerOrgTable" WHERE customer_member_budget_id = $1',
        "app_member_budgets": 'SELECT 1 FROM "LiteLLM_AppCustomerMemberTable" WHERE budget_id = $1',
        "app_member_overrides": 'SELECT 1 FROM "LiteLLM_AppCustomerMemberTable" WHERE budget_override_id = $1',
        "customer_member_overrides": 'SELECT 1 FROM "LiteLLM_CustomerMemberTable" WHERE budget_override_id = $1',
        "customer_team_overrides": 'SELECT 1 FROM "LiteLLM_CustomerTeamTable" WHERE budget_override_id = $1',
        "team_membership": 'SELECT 1 FROM "LiteLLM_TeamMembership" WHERE budget_id = $1',
        "organization_membership": 'SELECT 1 FROM "LiteLLM_OrganizationMembership" WHERE budget_id = $1',
    }
)
_NOT_THE_HOLDER_SQL: Final[Mapping[str, LiteralString]] = MappingProxyType(
    {
        "end_users": " AND user_id <> $2",
        "tags": " AND tag_name <> $2",
        "model_access_groups": " AND access_group_name <> $2",
        "organization": " AND organization_id <> $2",
        "keys": " AND token <> $2",
    }
)


def _other_reference_sql(holder_relation: str) -> LiteralString:
    checks: Final[LiteralString] = " UNION ALL ".join(
        [
            sql + _NOT_THE_HOLDER_SQL[relation] if relation == holder_relation else sql
            for relation, sql in _BUDGET_REFERENCE_SQL.items()
        ]
    )
    return f"SELECT EXISTS ({checks}) AS referenced"


_OTHER_REFERENCE_SQL: Final[Mapping[str, LiteralString]] = MappingProxyType(
    {relation: _other_reference_sql(relation) for relation in _NOT_THE_HOLDER_SQL}
)


class BudgetReader(Protocol):
    async def query_raw(self, query: LiteralString, *args: str) -> object: ...


class SharedBudgetTx(BudgetReader, Protocol):
    @property
    def litellm_budgettable(self) -> TableActions["prisma_models.LiteLLM_BudgetTable"]: ...


@dataclass(frozen=True, slots=True)
class BudgetHolder:
    relation: str
    id_column: str
    id: str
    current_budget_id: str | None


def customer_budget_holder(user_id: str, current_budget_id: str | None) -> BudgetHolder:
    return BudgetHolder(
        relation="end_users",
        id_column="user_id",
        id=user_id,
        current_budget_id=current_budget_id,
    )


def tag_budget_holder(tag_name: str, current_budget_id: str | None) -> BudgetHolder:
    return BudgetHolder(
        relation="tags",
        id_column="tag_name",
        id=tag_name,
        current_budget_id=current_budget_id,
    )


def access_group_budget_holder(access_group: str, current_budget_id: str | None) -> BudgetHolder:
    return BudgetHolder(
        relation="model_access_groups",
        id_column="access_group_name",
        id=access_group,
        current_budget_id=current_budget_id,
    )


def organization_budget_holder(organization_id: str, current_budget_id: str | None) -> BudgetHolder:
    return BudgetHolder(
        relation="organization",
        id_column="organization_id",
        id=organization_id,
        current_budget_id=current_budget_id,
    )


def key_budget_holder(token: str, current_budget_id: str | None) -> BudgetHolder:
    return BudgetHolder(
        relation="keys",
        id_column="token",
        id=token,
        current_budget_id=current_budget_id,
    )


async def budget_has_other_references(db: BudgetReader, budget_id: str, holder: BudgetHolder) -> bool:
    """Whether anything but ``holder`` uses the budget. Stops at the first other user it finds."""
    rows: Final = _HOLDER_ROWS.validate_python(
        await db.query_raw(_OTHER_REFERENCE_SQL[holder.relation], budget_id, holder.id)
    )
    return any(row.get("referenced") is True for row in rows) or await budget_is_named_outside_its_relations(
        db, budget_id
    )


def copied_budget_columns(shared: Mapping[str, object]) -> Mapping[str, object]:
    from prisma import Json

    carried: Final = {
        column: value
        for column, value in shared.items()
        if value is not None and column not in _UNCOPIED_BUDGET_COLUMNS and column not in BUDGET_REFERENCE_FIELDS
    }
    return _BUDGET_ROW.validate_python(
        {
            **{column: json.dumps(value) if isinstance(value, dict) else value for column, value in carried.items()},
            **({"budget_limits": Json(carried["budget_limits"])} if "budget_limits" in carried else {}),
        }
    )


def _json_value(value: object) -> object:
    if not isinstance(value, str) or not value.startswith(("{", "[")):
        return value
    try:
        return _JSON_VALUE.validate_json(value)
    except ValidationError:
        return value


def _is_copy_with_changes(
    stored: Mapping[str, object], shared: Mapping[str, object], changes: Mapping[str, object]
) -> bool:
    """Whether ``stored`` already holds what a new copy of ``shared`` with ``changes`` applied would hold."""
    wanted: Final = {**shared, **changes}
    return all(
        _json_value(stored.get(column)) == _json_value(wanted.get(column))
        for column in stored.keys() | wanted.keys()
        if column not in _UNCOPIED_BUDGET_COLUMNS
        and column not in BUDGET_REFERENCE_FIELDS
        and column != "budget_reset_at"
    )


async def _budget_row(tx: SharedBudgetTx, budget_id: str) -> Mapping[str, object] | None:
    row: Final = await tx.litellm_budgettable.find_unique(where={"budget_id": budget_id})
    return None if row is None else _BUDGET_ROW.validate_python(record_to_dict(row))


async def budget_id_to_edit(
    tx: SharedBudgetTx, holder: BudgetHolder, budget_id: str, changes: Mapping[str, object], actor: str
) -> str:
    """The row an edit through ``holder`` may write: ``budget_id``, or a copy linked to it when others use that row.

    Naming a shared budget again with the same limits reuses the copy the first call made."""
    locked: Final = _HOLDER_ROWS.validate_python(await tx.query_raw(_LOCK_HOLDER_SQL[holder.relation], holder.id))
    stored: Final = locked[0].get("budget_id") if locked else None
    target: Final = stored if budget_id == holder.current_budget_id and isinstance(stored, str) else budget_id
    if not await budget_has_other_references(tx, target, holder):
        return target
    shared: Final = await _budget_row(tx, target)
    if shared is None or all(shared.get(field) == value for field, value in changes.items()):
        return target
    if isinstance(stored, str) and stored != target:
        own: Final = await _budget_row(tx, stored)
        if (
            own is not None
            and _is_copy_with_changes(own, shared, changes)
            and not await budget_has_other_references(tx, stored, holder)
        ):
            return stored
    copied: Final = await tx.litellm_budgettable.create(
        data={
            **copied_budget_columns(shared),
            "created_by": actor,
            "updated_by": actor,
            holder.relation: {"connect": [{holder.id_column: holder.id}]},
        }
    )
    return copied.budget_id


async def held_budget_id_to_edit(
    prisma_client: "PrismaClient", holder: BudgetHolder, budget_id: str, changes: Mapping[str, object], actor: str
) -> str:
    """``budget_id_to_edit`` for a caller without a transaction, which opens one only when others use the budget.

    An entity attached to the budget right after the check sees the same limits as one attached after the edit."""
    db: Final = cast("BudgetReader", prisma_client.writer_db)  # cast-ok: the client exposes the same raw query
    if not await budget_has_other_references(db, budget_id, holder):
        return budget_id
    async with prisma_client.tx() as tx_ctx:
        tx: Final = cast("SharedBudgetTx", tx_ctx)  # cast-ok: transaction exposes the same table actions
        return await budget_id_to_edit(tx, holder, budget_id, changes, actor)
