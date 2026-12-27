from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSearchToolsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SearchToolsTable


class SearchToolsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSearchToolsRepository, client)

    async def record_by_search_tool_id(
        self, search_tool_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_SearchToolsTable | None":
        from prisma.models import LiteLLM_SearchToolsTable

        row: Final = await self._repository.record_by_search_tool_id(search_tool_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_SearchToolsTable, row)

    async def records_by_created_at_desc(self, *, use_writer: bool = False) -> Sequence["LiteLLM_SearchToolsTable"]:
        from prisma.models import LiteLLM_SearchToolsTable

        rows: Final = await self._repository.records_by_created_at_desc(use_writer=use_writer)
        return [LiteLLM_SearchToolsTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_SearchToolsTable"]:
        from prisma.models import LiteLLM_SearchToolsTable

        rows: Final = await self._repository.records(use_writer=use_writer)
        return [LiteLLM_SearchToolsTable.model_validate_json(row) for row in rows]
