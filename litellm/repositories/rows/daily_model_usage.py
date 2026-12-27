from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_records
from litellm.rust_bridge._rust import RustDailyModelUsageRepository


class DailyModelUsageRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyModelUsageRepository, client)

    async def increment_usage(
        self,
        date: str,
        model_group: str,
        model: str,
        custom_llm_provider: str,
        task_type: str,
        spend: float,
        prompt_tokens: int,
        completion_tokens: int,
        request_count: int,
        successful_requests: int,
        failed_requests: int,
        total_response_time_ms: int,
        timed_requests: int,
    ) -> int:
        return await self._repository.increment_usage(
            (date, model_group, model, custom_llm_provider, task_type),
            (spend, prompt_tokens, completion_tokens),
            (request_count, successful_requests, failed_requests),
            (total_response_time_ms, timed_requests),
        )

    async def task_usage(self, start: str, end: str, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.task_usage(
            start, end, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def deployment_usage(
        self, start: str, end: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.deployment_usage(
            start, end, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def selected_daily_usage(
        self, start: str, end: str, selected: Sequence[Mapping[str, str]], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.selected_daily_usage(
            start,
            end,
            encode_records(selected, ("model_group", "model", "custom_llm_provider")),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def daily_totals(self, start: str, end: str, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.daily_totals(
            start, end, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)
