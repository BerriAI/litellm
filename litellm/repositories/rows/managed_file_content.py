from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustManagedFileContentRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ManagedFileContentTable


class ManagedFileContentRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustManagedFileContentRepository, client)

    async def record_by_id(
        self, id_value: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedFileContentTable | None":
        from prisma.models import LiteLLM_ManagedFileContentTable

        row: Final = await self._repository.record_by_id(
            id_value, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedFileContentTable, row)

    async def delete_by_id(self, id_value: str) -> "LiteLLM_ManagedFileContentTable | None":
        from prisma.models import LiteLLM_ManagedFileContentTable

        stored: Final = await self._repository.delete_by_id(id_value)
        return rust_database.decode(LiteLLM_ManagedFileContentTable, stored)

    async def insert_record(self, content: bytes) -> "LiteLLM_ManagedFileContentTable":
        from prisma.models import LiteLLM_ManagedFileContentTable

        stored: Final = await self._repository.insert_record(content)
        return LiteLLM_ManagedFileContentTable.model_validate_json(stored)
