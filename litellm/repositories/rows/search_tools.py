from collections.abc import Sequence
from datetime import datetime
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

        row: Final = await self._repository.record_by_search_tool_id(
            search_tool_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_SearchToolsTable, row)

    async def records_by_created_at_desc(self, *, use_writer: bool = False) -> Sequence["LiteLLM_SearchToolsTable"]:
        from prisma.models import LiteLLM_SearchToolsTable

        rows: Final = await self._repository.records_by_created_at_desc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_SearchToolsTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_SearchToolsTable"]:
        from prisma.models import LiteLLM_SearchToolsTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_SearchToolsTable.model_validate_json(row) for row in rows]

    async def insert_record(
        self,
        search_tool_name: str,
        litellm_params: str,
        search_tool_info: str | None,
        created_at: datetime,
        updated_at: datetime,
    ) -> "LiteLLM_SearchToolsTable":
        from prisma.models import LiteLLM_SearchToolsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.insert_record(
            search_tool_name,
            litellm_params,
            search_tool_info,
            rust_database.utc(created_at),
            rust_database.utc(updated_at),
        )
        result: Final = LiteLLM_SearchToolsTable.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_searchtoolstable")
        return result

    async def delete_by_search_tool_id(self, search_tool_id: str) -> "LiteLLM_SearchToolsTable | None":
        from prisma.models import LiteLLM_SearchToolsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.delete_by_search_tool_id(search_tool_id)
        result: Final = rust_database.decode(LiteLLM_SearchToolsTable, stored)
        await publish_config_change_for_object_type("litellm_searchtoolstable")
        return result

    async def update_search_tool(
        self,
        search_tool_id: str,
        search_tool_name: str,
        litellm_params: str,
        search_tool_info: str | None,
        updated_at: datetime,
    ) -> "LiteLLM_SearchToolsTable | None":
        from prisma.models import LiteLLM_SearchToolsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.update_search_tool(
            search_tool_id, search_tool_name, litellm_params, search_tool_info, rust_database.utc(updated_at)
        )
        result: Final = rust_database.decode(LiteLLM_SearchToolsTable, stored)
        await publish_config_change_for_object_type("litellm_searchtoolstable")
        return result

    async def replace_stored_params(self, search_tool_id: str, expected: str, replacement: str) -> int:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        result: Final = await self._repository.replace_stored_params(search_tool_id, expected, replacement)
        await publish_config_change_for_object_type("litellm_searchtoolstable")
        return result
