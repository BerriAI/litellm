from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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

    async def file_cursor(
        self, all_owners: bool, creator: str | None, team: str | None, cursor: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedFileTable | None":
        from prisma.models import LiteLLM_ManagedFileTable

        stored: Final = await self._repository.file_cursor(
            all_owners, creator, team, cursor, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedFileTable, stored)

    async def visible_file_page(
        self,
        all_owners: bool,
        creator: str | None,
        team: str | None,
        model_keys: Sequence[str] | None,
        cursor: str | None,
        ascending: bool,
        take: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_ManagedFileTable]":
        from prisma.models import LiteLLM_ManagedFileTable

        stored: Final = await self._repository.visible_file_page(
            (all_owners, creator, team),
            list(model_keys) if model_keys is not None else None,
            (cursor, ascending, take),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_ManagedFileTable.model_validate_json(row) for row in stored]

    async def by_any_file_id(
        self, spellings: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ManagedFileTable]":
        from prisma.models import LiteLLM_ManagedFileTable

        stored: Final = await self._repository.by_any_file_id(
            list(spellings), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedFileTable.model_validate_json(row) for row in stored]

    async def owned_provider_files(
        self,
        all_owners: bool,
        creator: str | None,
        team: str | None,
        provider_ids: Sequence[str],
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_ManagedFileTable]":
        from prisma.models import LiteLLM_ManagedFileTable

        stored: Final = await self._repository.owned_provider_files(
            all_owners, creator, team, list(provider_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedFileTable.model_validate_json(row) for row in stored]

    async def provider_files(
        self, spellings: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ManagedFileTable]":
        from prisma.models import LiteLLM_ManagedFileTable

        stored: Final = await self._repository.provider_files(
            list(spellings), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedFileTable.model_validate_json(row) for row in stored]

    async def store_file(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> "LiteLLM_ManagedFileTable":
        from prisma.models import LiteLLM_ManagedFileTable

        stored: Final = await self._repository.store_file(
            encode_fields(
                insert_values,
                (
                    "unified_file_id",
                    "created_by",
                    "team_id",
                    "model_mappings",
                    "flat_model_file_ids",
                    "file_object",
                    "updated_by",
                    "storage_backend",
                    "storage_url",
                ),
                ("model_mappings", "file_object"),
            ),
            encode_fields(
                changes,
                (
                    "model_mappings",
                    "flat_model_file_ids",
                    "file_object",
                    "updated_by",
                    "storage_backend",
                    "storage_url",
                ),
                ("model_mappings", "file_object"),
            ),
        )
        return LiteLLM_ManagedFileTable.model_validate_json(stored)

    async def replace_contents_if_unchanged(self, file_id: str, expected: str | None, replacement: str) -> int:
        return await self._repository.replace_contents_if_unchanged(file_id, expected, replacement)

    async def repoint_file_owner(self, previous_owner: str, new_owner: str) -> int:
        return await self._repository.repoint_file_owner(previous_owner, new_owner)

    async def passthrough_page(
        self,
        all_owners: bool,
        creator: str | None,
        team: str | None,
        provider_marker: str,
        cursor_time: datetime | None,
        cursor_id: str | None,
        ascending: bool,
        take: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_ManagedFileTable]":
        from prisma.models import LiteLLM_ManagedFileTable

        stored: Final = await self._repository.passthrough_page(
            (all_owners, creator, team),
            provider_marker,
            (rust_database.utc(cursor_time) if cursor_time is not None else None, cursor_id, ascending),
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_ManagedFileTable.model_validate_json(row) for row in stored]
