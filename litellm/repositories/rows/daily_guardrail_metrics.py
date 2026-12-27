from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyGuardrailMetricsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DailyGuardrailMetrics


class DailyGuardrailMetricsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyGuardrailMetricsRepository, client)

    async def first_record_by_guardrail_id(
        self, guardrail_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_DailyGuardrailMetrics | None":
        from prisma.models import LiteLLM_DailyGuardrailMetrics

        stored: Final = await self._repository.first_record_by_guardrail_id(
            guardrail_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_DailyGuardrailMetrics, stored)

    async def daily_metrics(
        self, start: str, end: str, include_end: bool, guardrail_ids: Sequence[str] | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_DailyGuardrailMetrics]":
        from prisma.models import LiteLLM_DailyGuardrailMetrics

        stored: Final = await self._repository.daily_metrics(
            start,
            end,
            include_end,
            list(guardrail_ids) if guardrail_ids is not None else None,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_DailyGuardrailMetrics.model_validate_json(row) for row in stored]
