from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustHealthCheckRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_HealthCheckTable


class HealthCheckRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustHealthCheckRepository, client)

    async def health_history(
        self, model_name: str | None, status: str | None, take: int, skip: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_HealthCheckTable]":
        from prisma.models import LiteLLM_HealthCheckTable

        stored: Final = await self._repository.health_history(
            model_name, status, take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_HealthCheckTable.model_validate_json(row) for row in stored]
