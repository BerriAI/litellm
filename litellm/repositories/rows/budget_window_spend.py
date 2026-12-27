from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustBudgetWindowSpendRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_BudgetWindowSpend


class BudgetWindowSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustBudgetWindowSpendRepository, client)

    async def records_by_entity_id_in_and_entity_type(
        self, entity_id_in: Sequence[str], entity_type: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_BudgetWindowSpend]":
        from prisma.models import LiteLLM_BudgetWindowSpend

        stored: Final = await self._repository.records_by_entity_id_in_and_entity_type(
            list(entity_id_in), entity_type, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_BudgetWindowSpend.model_validate_json(row) for row in stored]

    async def roll_window(
        self, entity_type: str, entity_id: str, duration: str, window_start: datetime, now: datetime
    ) -> int:
        return await self._repository.roll_window(
            entity_type, entity_id, duration, rust_database.utc(window_start), rust_database.utc(now)
        )
