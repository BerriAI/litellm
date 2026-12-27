from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAppRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AppTable


class AppRowsRepository:
    async def record_by_app_id(self, app_id: str, *, use_writer: bool = False) -> "LiteLLM_AppTable | None":
        from prisma.models import LiteLLM_AppTable

        row: Final = await rust_database.required_repository(RustAppRepository).record_by_app_id(
            app_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_AppTable, row)
