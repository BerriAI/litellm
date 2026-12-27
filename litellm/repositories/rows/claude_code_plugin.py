from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustClaudeCodePluginRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ClaudeCodePluginTable


class ClaudeCodePluginRowsRepository:
    async def record_by_name(self, name: str, *, use_writer: bool = False) -> "LiteLLM_ClaudeCodePluginTable | None":
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        row: Final = await rust_database.required_repository(RustClaudeCodePluginRepository).record_by_name(
            name, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_ClaudeCodePluginTable, row)

    async def records_by_enabled(
        self, enabled: bool, *, use_writer: bool = False
    ) -> list["LiteLLM_ClaudeCodePluginTable"]:
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        rows: Final = await rust_database.required_repository(RustClaudeCodePluginRepository).records_by_enabled(
            enabled, use_writer=use_writer
        )
        return [LiteLLM_ClaudeCodePluginTable.model_validate_json(row) for row in rows]
