from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyModelUsageRepository

if TYPE_CHECKING:
    pass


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
