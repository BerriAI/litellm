from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyGuardrailUsageUnitsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DailyGuardrailUsageUnits


class DailyGuardrailUsageUnitsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyGuardrailUsageUnitsRepository, client)

    async def daily_units(
        self, start: str, end: str, guardrail_ids: Sequence[str] | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_DailyGuardrailUsageUnits]":
        from prisma.models import LiteLLM_DailyGuardrailUsageUnits

        stored: Final = await self._repository.daily_units(
            start,
            end,
            list(guardrail_ids) if guardrail_ids is not None else None,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_DailyGuardrailUsageUnits.model_validate_json(row) for row in stored]
