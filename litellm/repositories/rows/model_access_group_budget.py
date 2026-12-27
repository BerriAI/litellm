from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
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
