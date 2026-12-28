from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustManagedObjectRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ManagedObjectTable


class ManagedObjectRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustManagedObjectRepository, client)

    async def first_record_by_file_purpose_and_batch_processed(
        self, file_purpose: str, batch_processed: bool, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await self._repository.first_record_by_file_purpose_and_batch_processed(
            file_purpose, batch_processed, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def first_record_by_model_object_id_and_file_purpose(
        self, model_object_id: str, file_purpose: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await self._repository.first_record_by_model_object_id_and_file_purpose(
            model_object_id, file_purpose, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def first_record_by_unified_object_id_and_file_purpose(
        self, unified_object_id: str, file_purpose: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await self._repository.first_record_by_unified_object_id_and_file_purpose(
            unified_object_id, file_purpose, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def records_by_status_in_and_file_purpose_by_created_at_asc_take(
        self, status_in: Sequence[str], file_purpose: str, take: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedObjectTable"]:
        from prisma.models import LiteLLM_ManagedObjectTable

        rows: Final = await self._repository.records_by_status_in_and_file_purpose_by_created_at_asc_take(
            list(status_in), file_purpose, take, use_writer=rust_database.read_from_writer(use_writer)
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
    ) -> Sequence["LiteLLM_ManagedObjectTable"]:
        from prisma.models import LiteLLM_ManagedObjectTable

        rows: Final = await self._repository.records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(
            file_purpose,
            batch_processed,
            list(status_not_in),
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_ManagedObjectTable.model_validate_json(row) for row in rows]

    async def first_record_by_unified_object_id(
        self, unified_object_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await self._repository.first_record_by_unified_object_id(
            unified_object_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def records_by_file_purpose_and_created_by_in(
        self, file_purpose: str, created_by_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ManagedObjectTable"]:
        from prisma.models import LiteLLM_ManagedObjectTable

        rows: Final = await self._repository.records_by_file_purpose_and_created_by_in(
            file_purpose, list(created_by_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedObjectTable.model_validate_json(row) for row in rows]

    async def record_by_model_object_id(
        self, model_object_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await self._repository.record_by_model_object_id(
            model_object_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def first_record_by_model_object_id(
        self, model_object_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        row: Final = await self._repository.first_record_by_model_object_id(
            model_object_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, row)

    async def set_batch_status_if_unprocessed(
        self, id_value: str, batch_processed: bool, new_batch_processed: bool, status: str | None, file_object: str
    ) -> int:
        return await self._repository.set_batch_status_if_unprocessed(
            id_value, batch_processed, new_batch_processed, status, file_object
        )

    async def update_status_and_file_object_by_id(
        self, id_value: str, status: str | None, file_object: str
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.update_status_and_file_object_by_id(id_value, status, file_object)
        return rust_database.decode(LiteLLM_ManagedObjectTable, stored)

    async def update_rows_status_by_id_and_status_in(
        self, id_value: str, status_in: Sequence[str], status: str | None
    ) -> int:
        return await self._repository.update_rows_status_by_id_and_status_in(id_value, list(status_in), status)

    async def update_rows_model_object_id_by_id(self, id_value: str, model_object_id: str) -> int:
        return await self._repository.update_rows_model_object_id_by_id(id_value, model_object_id)

    async def update_rows_status_by_id_and_status(
        self, id_value: str, status: str | None, new_status: str | None
    ) -> int:
        return await self._repository.update_rows_status_by_id_and_status(id_value, status, new_status)

    async def update_rows_status_by_id_in(self, id_in: Sequence[str], status: str | None) -> int:
        return await self._repository.update_rows_status_by_id_in(list(id_in), status)

    async def update_container_owner(
        self, model_object_id: str, unified_object_id: str, file_object: str, updated_by: str | None
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.update_container_owner(
            model_object_id, unified_object_id, file_object, updated_by
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, stored)

    async def update_file_object(
        self, unified_object_id: str, file_object: str, updated_by: str | None
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.update_file_object(unified_object_id, file_object, updated_by)
        return rust_database.decode(LiteLLM_ManagedObjectTable, stored)

    async def touch_object(self, unified_object_id: str, updated_by: str | None) -> int:
        return await self._repository.touch_object(unified_object_id, updated_by)

    async def expire_stale_responses(self, cutoff: datetime, batch_size: int) -> int:
        return await self._repository.expire_stale_responses(rust_database.utc_instant(cutoff), batch_size)

    async def batch_cursor(
        self, all_owners: bool, creator: str | None, team: str | None, cursor: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.batch_cursor(
            all_owners, creator, team, cursor, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, stored)

    async def visible_batch_page(
        self,
        all_owners: bool,
        creator: str | None,
        team: str | None,
        cursor: str | None,
        take: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_ManagedObjectTable]":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.visible_batch_page(
            (all_owners, creator, team), cursor, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ManagedObjectTable.model_validate_json(row) for row in stored]

    async def first_by_either_object_id(
        self, object_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.first_by_either_object_id(
            object_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, stored)

    async def refresh_stored_object(self, unified_object_id: str, changes: Mapping[str, object]) -> int:
        return await self._repository.refresh_stored_object(
            unified_object_id, encode_fields(changes, ("file_object", "updated_by", "status"), ("file_object",))
        )

    async def store_object(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> "LiteLLM_ManagedObjectTable":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.store_object(
            encode_fields(
                insert_values,
                (
                    "unified_object_id",
                    "model_object_id",
                    "file_purpose",
                    "created_by",
                    "team_id",
                    "org_id",
                    "api_key",
                    "request_tags",
                    "end_user_id",
                    "file_object",
                    "updated_by",
                    "status",
                    "creator_billing_context",
                    "batch_processed",
                ),
                ("request_tags", "file_object", "creator_billing_context"),
            ),
            encode_fields(changes, ("file_object", "updated_by", "status"), ("file_object",)),
        )
        return LiteLLM_ManagedObjectTable.model_validate_json(stored)

    async def track_background_response(self, values: Mapping[str, object]) -> "LiteLLM_ManagedObjectTable":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.track_background_response(
            encode_fields(
                values,
                (
                    "unified_object_id",
                    "model_object_id",
                    "file_purpose",
                    "created_by",
                    "team_id",
                    "org_id",
                    "api_key",
                    "request_tags",
                    "end_user_id",
                    "file_object",
                    "updated_by",
                    "status",
                ),
                ("request_tags", "file_object"),
            )
        )
        return LiteLLM_ManagedObjectTable.model_validate_json(stored)

    async def legacy_polling_batches(
        self,
        excluded_statuses: Sequence[str],
        prefix: str | None,
        through: datetime,
        since: datetime | None,
        after_time: datetime | None,
        after_id: str | None,
        take: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_ManagedObjectTable]":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.legacy_polling_batches(
            (list(excluded_statuses), prefix),
            (rust_database.utc(through), rust_database.utc(since) if since is not None else None),
            (rust_database.utc(after_time) if after_time is not None else None, after_id),
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_ManagedObjectTable.model_validate_json(row) for row in stored]

    async def legacy_expire_unfinished_batch(
        self, record_id: str, updated_at: datetime, terminal: Sequence[str]
    ) -> int:
        return await self._repository.legacy_expire_unfinished_batch(
            record_id, rust_database.utc(updated_at), list(terminal)
        )

    async def legacy_finalize_unbilled_batch(
        self, record_id: str, updated_at: datetime, status: str, file_object: str
    ) -> int:
        return await self._repository.legacy_finalize_unbilled_batch(
            record_id, rust_database.utc(updated_at), status, file_object
        )

    async def legacy_retire_batch(self, record_id: str, updated_at: datetime) -> int:
        return await self._repository.legacy_retire_batch(record_id, rust_database.utc(updated_at))

    async def polling_batches(
        self,
        excluded_statuses: Sequence[str],
        prefix: str | None,
        through: datetime,
        since: datetime | None,
        after_time: datetime | None,
        after_id: str | None,
        take: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_ManagedObjectTable]":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.polling_batches(
            (list(excluded_statuses), prefix),
            (rust_database.utc(through), rust_database.utc(since) if since is not None else None),
            (rust_database.utc(after_time) if after_time is not None else None, after_id),
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_ManagedObjectTable.model_validate_json(row) for row in stored]

    async def expire_unfinished_batch(self, record_id: str, terminal: Sequence[str]) -> int:
        return await self._repository.expire_unfinished_batch(record_id, list(terminal))

    async def finalize_unbilled_batch(self, record_id: str, status: str, file_object: str) -> int:
        return await self._repository.finalize_unbilled_batch(record_id, status, file_object)

    async def retire_batch(self, record_id: str) -> int:
        return await self._repository.retire_batch(record_id)

    async def advance_batch_if_unchanged(
        self,
        batch_id: str,
        expected_status: str | None,
        before: datetime | None,
        file_object: str,
        status: str,
        updated_by: str | None,
    ) -> int:
        return await self._repository.advance_batch_if_unchanged(
            batch_id,
            (expected_status, rust_database.utc_instant(before) if before is not None else None),
            (file_object, status, updated_by),
        )

    async def insert_container(self, values: Mapping[str, object]) -> "LiteLLM_ManagedObjectTable":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.insert_container(
            encode_fields(
                values,
                ("unified_object_id", "model_object_id", "file_object", "file_purpose", "created_by", "updated_by"),
                ("file_object",),
            )
        )
        return LiteLLM_ManagedObjectTable.model_validate_json(stored)

    async def repoint_object_owner(self, previous_owner: str, new_owner: str) -> int:
        return await self._repository.repoint_object_owner(previous_owner, new_owner)

    async def object_cursor(
        self, all_owners: bool, creator: str | None, team: str | None, cursor: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedObjectTable | None":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.object_cursor(
            all_owners, creator, team, cursor, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ManagedObjectTable, stored)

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
    ) -> "Sequence[LiteLLM_ManagedObjectTable]":
        from prisma.models import LiteLLM_ManagedObjectTable

        stored: Final = await self._repository.passthrough_page(
            (all_owners, creator, team),
            provider_marker,
            (rust_database.utc(cursor_time) if cursor_time is not None else None, cursor_id, ascending),
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_ManagedObjectTable.model_validate_json(row) for row in stored]

    async def retire_completed_batch(
        self, batch_id: str, status: str | None, file_object: str, updated_at: datetime
    ) -> int:
        return await self._repository.retire_completed_batch(
            batch_id, status, file_object, rust_database.utc(updated_at)
        )

    async def save_batch_response(
        self, batch_id: str, status: str | None, file_object: str, updated_at: datetime
    ) -> int:
        return await self._repository.save_batch_response(batch_id, status, file_object, rust_database.utc(updated_at))
