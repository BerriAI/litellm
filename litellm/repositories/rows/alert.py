from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustAlertRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_Alert


class AlertRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAlertRepository, client)

    async def record_by_id(self, id_value: int, *, use_writer: bool = False) -> "LiteLLM_Alert | None":
        from prisma.models import LiteLLM_Alert

        row: Final = await self._repository.record_by_id(
            id_value, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_Alert, row)

    async def record_by_detection_key(self, detection_key: str, *, use_writer: bool = False) -> "LiteLLM_Alert | None":
        from prisma.models import LiteLLM_Alert

        row: Final = await self._repository.record_by_detection_key(
            detection_key, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_Alert, row)

    async def set_alert_status(self, id_value: int, status: str, updated_by: str | None) -> "LiteLLM_Alert | None":
        from prisma.models import LiteLLM_Alert

        stored: Final = await self._repository.set_alert_status(id_value, status, updated_by)
        return rust_database.decode(LiteLLM_Alert, stored)

    async def alert_history(self, requested: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.alert_history(requested)
        return rust_database.raw_rows(stored)

    async def latest_alert_id(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.latest_alert_id()
        return rust_database.raw_rows(stored)

    async def alert_recipients(self, after: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.alert_recipients(after)
        return rust_database.raw_rows(stored)

    async def set_open_status(self, status: str, actor: str, alert_type: str | None, categories: Sequence[str]) -> int:
        return await self._repository.set_open_status(status, actor, alert_type, list(categories))

    async def alert_summaries(
        self, after: int, through: int, categories: Sequence[str]
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.alert_summaries(after, through, list(categories))
        return rust_database.raw_rows(stored)

    async def record_detections(self, rows: str, remaining: int | None) -> int:
        return await self._repository.record_detections(rows, remaining)

    async def alert_page(
        self, status: str, before: int | None, categories: Sequence[str] | None, limit: int
    ) -> "Sequence[LiteLLM_Alert]":
        from prisma.models import LiteLLM_Alert

        stored: Final = await self._repository.alert_page(
            status, before, list(categories) if categories is not None else None, limit
        )
        return [LiteLLM_Alert.model_validate_json(row) for row in stored]

    async def create_alert(self, values: Mapping[str, object]) -> "LiteLLM_Alert":
        from prisma.models import LiteLLM_Alert

        stored: Final = await self._repository.create_alert(
            encode_fields(
                values,
                ("type", "resource_type", "resource_id", "window_start", "window_end", "evidence", "detection_key"),
                ("evidence",),
            )
        )
        return LiteLLM_Alert.model_validate_json(stored)
