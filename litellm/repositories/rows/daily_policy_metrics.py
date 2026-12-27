from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyPolicyMetricsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DailyPolicyMetrics


class DailyPolicyMetricsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyPolicyMetricsRepository, client)

    async def daily_metrics(
        self, start: str, end: str, include_end: bool, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_DailyPolicyMetrics]":
        from prisma.models import LiteLLM_DailyPolicyMetrics

        stored: Final = await self._repository.daily_metrics(
            start, end, include_end, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_DailyPolicyMetrics.model_validate_json(row) for row in stored]
