from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustBudgetRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_BudgetTable


class BudgetRowsRepository:
    async def first_record_by_budget_id(
        self, budget_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_BudgetTable | None":
        from prisma.models import LiteLLM_BudgetTable

        row: Final = await rust_database.required_repository(RustBudgetRepository).first_record_by_budget_id(
            budget_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_BudgetTable, row)

    async def records_by_budget_id_in(
        self, budget_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_BudgetTable"]:
        from prisma.models import LiteLLM_BudgetTable

        rows: Final = await rust_database.required_repository(RustBudgetRepository).records_by_budget_id_in(
            list(budget_id_in), use_writer=use_writer
        )
        return [LiteLLM_BudgetTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_BudgetTable"]:
        from prisma.models import LiteLLM_BudgetTable

        rows: Final = await rust_database.required_repository(RustBudgetRepository).records(use_writer=use_writer)
        return [LiteLLM_BudgetTable.model_validate_json(row) for row in rows]

    async def record_by_budget_id(self, budget_id: str, *, use_writer: bool = False) -> "LiteLLM_BudgetTable | None":
        from prisma.models import LiteLLM_BudgetTable

        row: Final = await rust_database.required_repository(RustBudgetRepository).record_by_budget_id(
            budget_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_BudgetTable, row)
