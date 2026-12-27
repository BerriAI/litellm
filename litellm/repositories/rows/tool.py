from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustToolRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ToolTable


class ToolRowsRepository:
    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_ToolTable"]:
        from prisma.models import LiteLLM_ToolTable

        rows: Final = await rust_database.required_repository(RustToolRepository).records(use_writer=use_writer)
        return [LiteLLM_ToolTable.model_validate_json(row) for row in rows]

    async def record_by_tool_name(self, tool_name: str, *, use_writer: bool = False) -> "LiteLLM_ToolTable | None":
        from prisma.models import LiteLLM_ToolTable

        row: Final = await rust_database.required_repository(RustToolRepository).record_by_tool_name(
            tool_name, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_ToolTable, row)

    async def records_by_tool_name_in(
        self, tool_name_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_ToolTable"]:
        from prisma.models import LiteLLM_ToolTable

        rows: Final = await rust_database.required_repository(RustToolRepository).records_by_tool_name_in(
            list(tool_name_in), use_writer=use_writer
        )
        return [LiteLLM_ToolTable.model_validate_json(row) for row in rows]
