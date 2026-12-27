from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustMcpToolsetRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPToolsetTable


class McpToolsetRowsRepository:
    async def record_by_toolset_id(
        self, toolset_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPToolsetTable | None":
        from prisma.models import LiteLLM_MCPToolsetTable

        row: Final = await rust_database.required_repository(RustMcpToolsetRepository).record_by_toolset_id(
            toolset_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_MCPToolsetTable, row)

    async def first_record_by_toolset_name(
        self, toolset_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPToolsetTable | None":
        from prisma.models import LiteLLM_MCPToolsetTable

        row: Final = await rust_database.required_repository(RustMcpToolsetRepository).first_record_by_toolset_name(
            toolset_name, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_MCPToolsetTable, row)
