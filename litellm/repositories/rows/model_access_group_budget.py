from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustModelAccessGroupBudgetRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ModelAccessGroupBudgetTable


class ModelAccessGroupBudgetRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustModelAccessGroupBudgetRepository, client)

    async def record_by_access_group_name_with_budget(
        self, access_group_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_ModelAccessGroupBudgetTable | None":
        from prisma.models import LiteLLM_ModelAccessGroupBudgetTable

        stored: Final = await self._repository.record_by_access_group_name_with_budget(
            access_group_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ModelAccessGroupBudgetTable, stored)

    async def records_with_budget(self, *, use_writer: bool = False) -> "Sequence[LiteLLM_ModelAccessGroupBudgetTable]":
        from prisma.models import LiteLLM_ModelAccessGroupBudgetTable

        stored: Final = await self._repository.records_with_budget(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ModelAccessGroupBudgetTable.model_validate_json(row) for row in stored]

    async def increment_spend(self, access_group_name: str, cost: float) -> int:
        return await self._repository.increment_spend(access_group_name, cost)

    async def delete_by_access_group_name(self, access_group_name: str) -> "LiteLLM_ModelAccessGroupBudgetTable | None":
        from prisma.models import LiteLLM_ModelAccessGroupBudgetTable

        stored: Final = await self._repository.delete_by_access_group_name(access_group_name)
        return rust_database.decode(LiteLLM_ModelAccessGroupBudgetTable, stored)

    async def upsert_budget(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> "LiteLLM_ModelAccessGroupBudgetTable":
        from prisma.models import LiteLLM_ModelAccessGroupBudgetTable

        stored: Final = await self._repository.upsert_budget(
            encode_fields(insert_values, ("access_group_name", "budget_id", "created_by", "updated_by")),
            encode_fields(changes, ("budget_id", "updated_by")),
        )
        return LiteLLM_ModelAccessGroupBudgetTable.model_validate_json(stored)

    async def rows_for_spend_reset(
        self, budget_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ModelAccessGroupBudgetTable]":
        from prisma.models import LiteLLM_ModelAccessGroupBudgetTable

        stored: Final = await self._repository.rows_for_spend_reset(
            list(budget_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ModelAccessGroupBudgetTable.model_validate_json(row) for row in stored]

    async def reset_linked_spend(self, budgets: str) -> int:
        return await self._repository.reset_linked_spend(budgets)

    async def lock_reset_rows(self, budget_ids: Sequence[str]) -> None:
        await self._repository.lock_reset_rows(list(budget_ids))
