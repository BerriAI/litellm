from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAppGroupRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AppGroupTable


class AppGroupRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAppGroupRepository, client)

    async def record_by_app_group_id(
        self, app_group_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AppGroupTable | None":
        from prisma.models import LiteLLM_AppGroupTable

        row: Final = await self._repository.record_by_app_group_id(
            app_group_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AppGroupTable, row)
