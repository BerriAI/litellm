from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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

    async def lock_toolset(self, toolset_id: str) -> None:
        await self._repository.lock_toolset(toolset_id)

    async def change_toolset(self, toolset_id: str, changes: Mapping[str, object]) -> "LiteLLM_MCPToolsetTable | None":
        from prisma.models import LiteLLM_MCPToolsetTable

        stored: Final = await self._repository.change_toolset(
            toolset_id,
            encode_fields(changes, ("toolset_name", "description", "tools", "updated_at", "updated_by"), ("tools",)),
        )
        return rust_database.decode(LiteLLM_MCPToolsetTable, stored)

    async def create_toolset(self, values: Mapping[str, object]) -> "LiteLLM_MCPToolsetTable":
        from prisma.models import LiteLLM_MCPToolsetTable

        stored: Final = await self._repository.create_toolset(
            encode_fields(
                values,
                (
                    "toolset_id",
                    "toolset_name",
                    "description",
                    "tools",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
                ("tools",),
            )
        )
        return LiteLLM_MCPToolsetTable.model_validate_json(stored)

    async def toolsets_by_id(
        self, ids: Sequence[str] | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_MCPToolsetTable]":
        from prisma.models import LiteLLM_MCPToolsetTable

        stored: Final = await self._repository.toolsets_by_id(
            list(ids) if ids is not None else None, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPToolsetTable.model_validate_json(row) for row in stored]
