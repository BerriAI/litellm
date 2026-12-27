from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustAuditLogRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AuditLog


class AuditLogRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAuditLogRepository, client)

    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> "LiteLLM_AuditLog | None":
        from prisma.models import LiteLLM_AuditLog

        row: Final = await self._repository.record_by_id(
            id_value, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AuditLog, row)

    async def search_page(
        self,
        filters: Mapping[str, str | None],
        visible_tables: Sequence[str] | None,
        sort_by: str,
        descending: bool,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_AuditLog]":
        from prisma.models import LiteLLM_AuditLog

        stored: Final = await self._repository.search_page(
            encode_fields(
                filters,
                (
                    "changed_by",
                    "changed_by_api_key",
                    "action",
                    "table_name",
                    "object_id",
                    "start_date",
                    "end_date",
                    "object_team_id",
                    "object_key_hash",
                    "search",
                ),
            ),
            list(visible_tables) if visible_tables is not None else None,
            (sort_by, descending),
            (take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_AuditLog.model_validate_json(row) for row in stored]

    async def count_search(
        self, filters: Mapping[str, str | None], visible_tables: Sequence[str] | None, *, use_writer: bool = False
    ) -> int:
        return await self._repository.count_search(
            encode_fields(
                filters,
                (
                    "changed_by",
                    "changed_by_api_key",
                    "action",
                    "table_name",
                    "object_id",
                    "start_date",
                    "end_date",
                    "object_team_id",
                    "object_key_hash",
                    "search",
                ),
            ),
            list(visible_tables) if visible_tables is not None else None,
            use_writer=rust_database.read_from_writer(use_writer),
        )
