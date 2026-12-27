from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustToolRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ToolTable


class ToolRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustToolRepository, client)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_ToolTable"]:
        from prisma.models import LiteLLM_ToolTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_ToolTable.model_validate_json(row) for row in rows]

    async def record_by_tool_name(self, tool_name: str, *, use_writer: bool = False) -> "LiteLLM_ToolTable | None":
        from prisma.models import LiteLLM_ToolTable

        row: Final = await self._repository.record_by_tool_name(
            tool_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ToolTable, row)

    async def records_by_tool_name_in(
        self, tool_name_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ToolTable"]:
        from prisma.models import LiteLLM_ToolTable

        rows: Final = await self._repository.records_by_tool_name_in(
            list(tool_name_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ToolTable.model_validate_json(row) for row in rows]
