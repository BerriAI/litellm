from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustManagedFileRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ManagedFileTable


class ManagedFileRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustManagedFileRepository, client)

    async def first_record_by_unified_file_id(
        self, unified_file_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedFileTable | None":
        from prisma.models import LiteLLM_ManagedFileTable

        row: Final = await self._repository.first_record_by_unified_file_id(
            unified_file_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedFileTable, row)

    async def first_record_by_flat_model_file_ids_has(
        self, flat_model_file_ids_has: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedFileTable | None":
        from prisma.models import LiteLLM_ManagedFileTable

        row: Final = await self._repository.first_record_by_flat_model_file_ids_has(
            flat_model_file_ids_has, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedFileTable, row)

    async def records_by_flat_model_file_ids_has(
        self, flat_model_file_ids_has: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedFileTable"]:
        from prisma.models import LiteLLM_ManagedFileTable

        rows: Final = await self._repository.records_by_flat_model_file_ids_has(
            flat_model_file_ids_has, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedFileTable.model_validate_json(row) for row in rows]

    async def records_by_flat_model_file_ids_has_by_created_at_asc(
        self, flat_model_file_ids_has: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedFileTable"]:
        from prisma.models import LiteLLM_ManagedFileTable

        rows: Final = await self._repository.records_by_flat_model_file_ids_has_by_created_at_asc(
            flat_model_file_ids_has, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedFileTable.model_validate_json(row) for row in rows]

    async def records_by_unified_file_id_in(
        self, unified_file_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedFileTable"]:
        from prisma.models import LiteLLM_ManagedFileTable

        rows: Final = await self._repository.records_by_unified_file_id_in(
            list(unified_file_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedFileTable.model_validate_json(row) for row in rows]

    async def delete_by_unified_file_id(self, unified_file_id: str) -> "LiteLLM_ManagedFileTable | None":
        from prisma.models import LiteLLM_ManagedFileTable

        stored: Final = await self._repository.delete_by_unified_file_id(unified_file_id)
        return rust_database.decode(LiteLLM_ManagedFileTable, stored)

    async def delete_rows_by_unified_file_id_in(self, unified_file_id_in: Sequence[str]) -> int:
        return await self._repository.delete_rows_by_unified_file_id_in(list(unified_file_id_in))
