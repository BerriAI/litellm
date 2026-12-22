import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter
from typing_extensions import LiteralString

from litellm.proxy.management_helpers.customer_hierarchy import BUDGET_REFERENCE_FIELDS
from litellm.proxy.management_helpers.utils import budget_is_named_outside_its_relations
from litellm.repositories.base_repository import record_to_dict
from litellm.repositories.prisma_protocols import TableActions

if TYPE_CHECKING:
    from prisma import models as prisma_models

_BUDGET_ROW: Final = TypeAdapter(dict[str, object])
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


class SharedBudgetTx(Protocol):
    async def query_raw(self, query: LiteralString, *args: str) -> object: ...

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


async def budget_has_other_references(
    tx: SharedBudgetTx, budget_id: str, relation: str, holder: Mapping[str, str]
) -> bool:
    held_only_by_holder: Final = await tx.litellm_budgettable.count(
        where={
            "budget_id": budget_id,
            relation: {"every": holder},
            **{field: {"none": {}} for field in BUDGET_REFERENCE_FIELDS if field != relation},
        }
    )
    return held_only_by_holder == 0 or await budget_is_named_outside_its_relations(tx, budget_id)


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


async def budget_id_to_edit(
    tx: SharedBudgetTx, holder: BudgetHolder, budget_id: str, changes: Mapping[str, object], actor: str
) -> str:
    """The row an edit through ``holder`` may write: ``budget_id``, or a new copy linked to it when others use that row."""
    locked: Final = _HOLDER_ROWS.validate_python(await tx.query_raw(_LOCK_HOLDER_SQL[holder.relation], holder.id))
    stored: Final = locked[0].get("budget_id") if locked else None
    target: Final = stored if budget_id == holder.current_budget_id and isinstance(stored, str) else budget_id
    identity: Final = {holder.id_column: holder.id}
    if not await budget_has_other_references(tx, target, holder.relation, identity):
        return target
    shared_row: Final = await tx.litellm_budgettable.find_unique(where={"budget_id": target})
    if shared_row is None:
        return target
    shared: Final = _BUDGET_ROW.validate_python(record_to_dict(shared_row))
    if all(shared.get(field) == value for field, value in changes.items()):
        return target
    copied: Final = await tx.litellm_budgettable.create(
        data={
            **copied_budget_columns(shared),
            "created_by": actor,
            "updated_by": actor,
            holder.relation: {"connect": [identity]},
        }
    )
    return copied.budget_id
