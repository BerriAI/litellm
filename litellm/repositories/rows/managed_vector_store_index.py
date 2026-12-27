from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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

    async def create_vector_index(self, values: Mapping[str, object]) -> "LiteLLM_ManagedVectorStoreIndexTable":
        from prisma.models import LiteLLM_ManagedVectorStoreIndexTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.create_vector_index(
            encode_fields(
                values,
                (
                    "id",
                    "index_name",
                    "litellm_params",
                    "index_info",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
                ("litellm_params", "index_info"),
            )
        )
        result: Final = LiteLLM_ManagedVectorStoreIndexTable.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_managedvectorstoreindextable")
        return result
