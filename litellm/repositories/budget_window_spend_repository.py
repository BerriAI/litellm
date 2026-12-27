from datetime import datetime, timezone

from litellm.models.budget_window_spend import BudgetWindowSpend
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustBudgetWindowSpendRepository


class BudgetWindowSpendRepository:
    async def find(
        self, entity_type: str, entity_id: str, window_duration: str, *, use_writer: bool = False
    ) -> BudgetWindowSpend | None:
        """The window row at this primary key, from the writer when ``use_writer`` is set."""
        return rust_database.decode(
            BudgetWindowSpend,
            await rust_database.required_repository(RustBudgetWindowSpendRepository).find(
                entity_type, entity_id, window_duration, use_writer=use_writer
            ),
        )

    async def open(
        self,
        entity_type: str,
        entity_id: str,
        window_duration: str,
        window_start: datetime,
        replaces_window_start: datetime | None,
    ) -> None:
        await rust_database.required_repository(RustBudgetWindowSpendRepository).open(
            entity_type,
            entity_id,
            window_duration,
            _utc(window_start),
            None if replaces_window_start is None else _utc(replaces_window_start),
        )


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
