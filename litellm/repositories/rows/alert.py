from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAlertRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_Alert


class AlertRowsRepository:
    async def record_by_id(self, id_value: int, *, use_writer: bool = False) -> "LiteLLM_Alert | None":
        from prisma.models import LiteLLM_Alert

        row: Final = await rust_database.required_repository(RustAlertRepository).record_by_id(
            id_value, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_Alert, row)

    async def record_by_detection_key(self, detection_key: str, *, use_writer: bool = False) -> "LiteLLM_Alert | None":
        from prisma.models import LiteLLM_Alert

        row: Final = await rust_database.required_repository(RustAlertRepository).record_by_detection_key(
            detection_key, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_Alert, row)
