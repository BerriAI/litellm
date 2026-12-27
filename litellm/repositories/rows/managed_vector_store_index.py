from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustManagedVectorStoreIndexRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ManagedVectorStoreIndexTable


class ManagedVectorStoreIndexRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustManagedVectorStoreIndexRepository, client)

    async def record_by_index_name(
        self, index_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedVectorStoreIndexTable | None":
        from prisma.models import LiteLLM_ManagedVectorStoreIndexTable

        row: Final = await self._repository.record_by_index_name(
            index_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedVectorStoreIndexTable, row)

    async def records_by_created_at_desc(
        self, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedVectorStoreIndexTable"]:
        from prisma.models import LiteLLM_ManagedVectorStoreIndexTable

        rows: Final = await self._repository.records_by_created_at_desc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedVectorStoreIndexTable.model_validate_json(row) for row in rows]

    async def records(
        self, *, prefer_writer: bool = False, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedVectorStoreIndexTable"]:
        from prisma.models import LiteLLM_ManagedVectorStoreIndexTable

        rows: Final = await self._repository.records(
            prefer_writer=prefer_writer, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedVectorStoreIndexTable.model_validate_json(row) for row in rows]
