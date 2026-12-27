from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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

    async def record_health_check(self, values: Mapping[str, object]) -> "LiteLLM_HealthCheckTable":
        from prisma.models import LiteLLM_HealthCheckTable

        stored: Final = await self._repository.record_health_check(
            encode_fields(
                values,
                (
                    "health_check_id",
                    "model_name",
                    "model_id",
                    "status",
                    "healthy_count",
                    "unhealthy_count",
                    "error_message",
                    "response_time_ms",
                    "details",
                    "checked_by",
                    "checked_at",
                    "created_at",
                    "updated_at",
                ),
                ("details",),
            )
        )
        return LiteLLM_HealthCheckTable.model_validate_json(stored)

    async def latest_for_models(
        self, names: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.latest_for_models(
            list(names), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(
            stored, timestamp_columns=("checked_at", "created_at", "updated_at"), float_columns=("response_time_ms",)
        )

    async def latest_checks(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.latest_checks(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(
            stored, timestamp_columns=("checked_at", "created_at", "updated_at"), float_columns=("response_time_ms",)
        )
