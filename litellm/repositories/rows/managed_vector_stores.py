from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustManagedVectorStoresRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ManagedVectorStoresTable


class ManagedVectorStoresRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustManagedVectorStoresRepository, client)

    async def records_by_vector_store_id_in_take(
        self, vector_store_id_in: Sequence[str], take: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedVectorStoresTable"]:
        from prisma.models import LiteLLM_ManagedVectorStoresTable

        rows: Final = await self._repository.records_by_vector_store_id_in_take(
            list(vector_store_id_in), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedVectorStoresTable.model_validate_json(row) for row in rows]

    async def record_by_vector_store_id(
        self, vector_store_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedVectorStoresTable | None":
        from prisma.models import LiteLLM_ManagedVectorStoresTable

        row: Final = await self._repository.record_by_vector_store_id(
            vector_store_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedVectorStoresTable, row)

    async def records_by_vector_store_name_by_created_at_desc(
        self, vector_store_name: str, *, prefer_writer: bool = False, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedVectorStoresTable"]:
        from prisma.models import LiteLLM_ManagedVectorStoresTable

        rows: Final = await self._repository.records_by_vector_store_name_by_created_at_desc(
            vector_store_name, prefer_writer=prefer_writer, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedVectorStoresTable.model_validate_json(row) for row in rows]

    async def records_by_created_at_desc(
        self, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedVectorStoresTable"]:
        from prisma.models import LiteLLM_ManagedVectorStoresTable

        rows: Final = await self._repository.records_by_created_at_desc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedVectorStoresTable.model_validate_json(row) for row in rows]

    async def records_by_vector_store_id_in(
        self, vector_store_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedVectorStoresTable"]:
        from prisma.models import LiteLLM_ManagedVectorStoresTable

        rows: Final = await self._repository.records_by_vector_store_id_in(
            list(vector_store_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedVectorStoresTable.model_validate_json(row) for row in rows]

    async def update_vector_store_metadata_by_vector_store_id(
        self, vector_store_id: str, vector_store_metadata: str | None
    ) -> "LiteLLM_ManagedVectorStoresTable | None":
        from prisma.models import LiteLLM_ManagedVectorStoresTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.update_vector_store_metadata_by_vector_store_id(
            vector_store_id, vector_store_metadata
        )
        result: Final = rust_database.decode(LiteLLM_ManagedVectorStoresTable, stored)
        await publish_config_change_for_object_type("litellm_managedvectorstorestable")
        return result

    async def delete_by_vector_store_id(self, vector_store_id: str) -> "LiteLLM_ManagedVectorStoresTable | None":
        from prisma.models import LiteLLM_ManagedVectorStoresTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.delete_by_vector_store_id(vector_store_id)
        result: Final = rust_database.decode(LiteLLM_ManagedVectorStoresTable, stored)
        await publish_config_change_for_object_type("litellm_managedvectorstorestable")
        return result

    async def insert_vector_store(self, values: Mapping[str, object]) -> "LiteLLM_ManagedVectorStoresTable":
        from prisma.models import LiteLLM_ManagedVectorStoresTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.insert_vector_store(
            encode_fields(
                values,
                (
                    "vector_store_id",
                    "custom_llm_provider",
                    "vector_store_name",
                    "vector_store_description",
                    "vector_store_metadata",
                    "created_at",
                    "updated_at",
                    "litellm_credential_name",
                    "litellm_params",
                    "team_id",
                    "user_id",
                ),
                ("vector_store_metadata", "litellm_params"),
            )
        )
        result: Final = LiteLLM_ManagedVectorStoresTable.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_managedvectorstorestable")
        return result

    async def change_vector_store(
        self, vector_store_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_ManagedVectorStoresTable | None":
        from prisma.models import LiteLLM_ManagedVectorStoresTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.change_vector_store(
            vector_store_id,
            encode_fields(
                changes,
                (
                    "custom_llm_provider",
                    "vector_store_name",
                    "vector_store_description",
                    "vector_store_metadata",
                    "updated_at",
                    "litellm_credential_name",
                    "litellm_params",
                    "team_id",
                    "user_id",
                ),
                ("vector_store_metadata", "litellm_params"),
            ),
        )
        result: Final = rust_database.decode(LiteLLM_ManagedVectorStoresTable, stored)
        await publish_config_change_for_object_type("litellm_managedvectorstorestable")
        return result
