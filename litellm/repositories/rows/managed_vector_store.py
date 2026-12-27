from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustManagedVectorStoreRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ManagedVectorStoreTable


class ManagedVectorStoreRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustManagedVectorStoreRepository, client)

    async def first_record_by_unified_resource_id(
        self, unified_resource_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedVectorStoreTable | None":
        from prisma.models import LiteLLM_ManagedVectorStoreTable

        stored: Final = await self._repository.first_record_by_unified_resource_id(
            unified_resource_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedVectorStoreTable, stored)

    async def delete_by_unified_resource_id(self, unified_resource_id: str) -> "LiteLLM_ManagedVectorStoreTable | None":
        from prisma.models import LiteLLM_ManagedVectorStoreTable

        stored: Final = await self._repository.delete_by_unified_resource_id(unified_resource_id)
        return rust_database.decode(LiteLLM_ManagedVectorStoreTable, stored)

    async def visible_resources(
        self,
        admin: bool,
        creator: str | None,
        team: str | None,
        cursor: str | None,
        filters: str | None,
        take: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_ManagedVectorStoreTable]":
        from prisma.models import LiteLLM_ManagedVectorStoreTable

        stored: Final = await self._repository.visible_resources(
            (admin, creator, team), cursor, filters, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedVectorStoreTable.model_validate_json(row) for row in stored]

    async def store_resource(self, values: Mapping[str, object]) -> "LiteLLM_ManagedVectorStoreTable":
        from prisma.models import LiteLLM_ManagedVectorStoreTable

        stored: Final = await self._repository.store_resource(
            encode_fields(
                values,
                (
                    "id",
                    "unified_resource_id",
                    "resource_object",
                    "model_mappings",
                    "flat_model_resource_ids",
                    "storage_backend",
                    "storage_url",
                    "created_at",
                    "created_by",
                    "team_id",
                    "updated_at",
                    "updated_by",
                ),
                ("resource_object", "model_mappings"),
            )
        )
        return LiteLLM_ManagedVectorStoreTable.model_validate_json(stored)

    async def repoint_store_owner(self, previous_owner: str, new_owner: str) -> int:
        return await self._repository.repoint_store_owner(previous_owner, new_owner)
