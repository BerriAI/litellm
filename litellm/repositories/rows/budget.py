from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustBudgetRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_BudgetTable


class BudgetRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustBudgetRepository, client)

    async def first_record_by_budget_id(
        self, budget_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_BudgetTable | None":
        from prisma.models import LiteLLM_BudgetTable

        row: Final = await self._repository.first_record_by_budget_id(
            budget_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_BudgetTable, row)

    async def records_by_budget_id_in(
        self, budget_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_BudgetTable"]:
        from prisma.models import LiteLLM_BudgetTable

        rows: Final = await self._repository.records_by_budget_id_in(
            list(budget_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_BudgetTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_BudgetTable"]:
        from prisma.models import LiteLLM_BudgetTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_BudgetTable.model_validate_json(row) for row in rows]

    async def record_by_budget_id(self, budget_id: str, *, use_writer: bool = False) -> "LiteLLM_BudgetTable | None":
        from prisma.models import LiteLLM_BudgetTable

        row: Final = await self._repository.record_by_budget_id(
            budget_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_BudgetTable, row)

    async def delete_by_budget_id(self, budget_id: str) -> "LiteLLM_BudgetTable | None":
        from prisma.models import LiteLLM_BudgetTable

        stored: Final = await self._repository.delete_by_budget_id(budget_id)
        return rust_database.decode(LiteLLM_BudgetTable, stored)
