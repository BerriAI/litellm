from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustManagedObjectRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ManagedObjectTable


class ManagedObjectRowsRepository:
    async def first_record_by_file_purpose_and_batch_processed(
        self, file_purpose: str, batch_processed: bool, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await rust_database.required_repository(
            RustManagedObjectRepository
        ).first_record_by_file_purpose_and_batch_processed(file_purpose, batch_processed, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def first_record_by_model_object_id_and_file_purpose(
        self, model_object_id: str, file_purpose: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await rust_database.required_repository(
            RustManagedObjectRepository
        ).first_record_by_model_object_id_and_file_purpose(model_object_id, file_purpose, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def first_record_by_unified_object_id_and_file_purpose(
        self, unified_object_id: str, file_purpose: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await rust_database.required_repository(
            RustManagedObjectRepository
        ).first_record_by_unified_object_id_and_file_purpose(unified_object_id, file_purpose, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def records_by_status_in_and_file_purpose_by_created_at_asc_take(
        self, status_in: Sequence[str], file_purpose: str, take: int, *, use_writer: bool = False
    ) -> list["LiteLLM_ManagedObjectTable"]:
        from prisma.models import LiteLLM_ManagedObjectTable

        rows: Final = await rust_database.required_repository(
            RustManagedObjectRepository
        ).records_by_status_in_and_file_purpose_by_created_at_asc_take(
            list(status_in), file_purpose, take, use_writer=use_writer
        )
        return [LiteLLM_ManagedObjectTable.model_validate_json(row) for row in rows]

    async def records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(
        self,
        file_purpose: str,
        batch_processed: bool,
        status_not_in: Sequence[str],
        take: int,
        *,
        use_writer: bool = False,
    ) -> list["LiteLLM_ManagedObjectTable"]:
        from prisma.models import LiteLLM_ManagedObjectTable

        rows: Final = await rust_database.required_repository(
            RustManagedObjectRepository
        ).records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(
            file_purpose, batch_processed, list(status_not_in), take, use_writer=use_writer
        )
        return [LiteLLM_ManagedObjectTable.model_validate_json(row) for row in rows]

    async def first_record_by_unified_object_id(
        self, unified_object_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await rust_database.required_repository(
            RustManagedObjectRepository
        ).first_record_by_unified_object_id(unified_object_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def records_by_file_purpose_and_created_by_in(
        self, file_purpose: str, created_by_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_ManagedObjectTable"]:
        from prisma.models import LiteLLM_ManagedObjectTable

        rows: Final = await rust_database.required_repository(
            RustManagedObjectRepository
        ).records_by_file_purpose_and_created_by_in(file_purpose, list(created_by_in), use_writer=use_writer)
        return [LiteLLM_ManagedObjectTable.model_validate_json(row) for row in rows]

    async def record_by_model_object_id(
        self, model_object_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await rust_database.required_repository(RustManagedObjectRepository).record_by_model_object_id(
            model_object_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def first_record_by_model_object_id(
        self, model_object_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await rust_database.required_repository(
            RustManagedObjectRepository
        ).first_record_by_model_object_id(model_object_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)
