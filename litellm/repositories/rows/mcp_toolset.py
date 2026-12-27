from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustMcpToolsetRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPToolsetTable


class McpToolsetRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustMcpToolsetRepository, client)

    async def record_by_toolset_id(
        self, toolset_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPToolsetTable | None":
        from prisma.models import LiteLLM_MCPToolsetTable

        row: Final = await self._repository.record_by_toolset_id(
            toolset_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MCPToolsetTable, row)

    async def first_record_by_toolset_name(
        self, toolset_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPToolsetTable | None":
        from prisma.models import LiteLLM_MCPToolsetTable

        row: Final = await self._repository.first_record_by_toolset_name(
            toolset_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MCPToolsetTable, row)

    async def delete_by_toolset_id(self, toolset_id: str) -> "LiteLLM_MCPToolsetTable | None":
        from prisma.models import LiteLLM_MCPToolsetTable

        stored: Final = await self._repository.delete_by_toolset_id(toolset_id)
        return rust_database.decode(LiteLLM_MCPToolsetTable, stored)
