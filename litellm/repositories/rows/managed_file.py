from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustManagedFileRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ManagedFileTable


class ManagedFileRowsRepository:
    async def first_record_by_unified_file_id(
        self, unified_file_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedFileTable | None":
        from prisma.models import LiteLLM_ManagedFileTable

        row: Final = await rust_database.required_repository(RustManagedFileRepository).first_record_by_unified_file_id(
            unified_file_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_ManagedFileTable, row)

    async def first_record_by_flat_model_file_ids_has(
        self, flat_model_file_ids_has: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedFileTable | None":
        from prisma.models import LiteLLM_ManagedFileTable

        row: Final = await rust_database.required_repository(
            RustManagedFileRepository
        ).first_record_by_flat_model_file_ids_has(flat_model_file_ids_has, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ManagedFileTable, row)

    async def records_by_flat_model_file_ids_has(
        self, flat_model_file_ids_has: str, *, use_writer: bool = False
    ) -> list["LiteLLM_ManagedFileTable"]:
        from prisma.models import LiteLLM_ManagedFileTable

        rows: Final = await rust_database.required_repository(
            RustManagedFileRepository
        ).records_by_flat_model_file_ids_has(flat_model_file_ids_has, use_writer=use_writer)
        return [LiteLLM_ManagedFileTable.model_validate_json(row) for row in rows]

    async def records_by_flat_model_file_ids_has_by_created_at_asc(
        self, flat_model_file_ids_has: str, *, use_writer: bool = False
    ) -> list["LiteLLM_ManagedFileTable"]:
        from prisma.models import LiteLLM_ManagedFileTable

        rows: Final = await rust_database.required_repository(
            RustManagedFileRepository
        ).records_by_flat_model_file_ids_has_by_created_at_asc(flat_model_file_ids_has, use_writer=use_writer)
        return [LiteLLM_ManagedFileTable.model_validate_json(row) for row in rows]
