from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustClaudeCodePluginRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ClaudeCodePluginTable


class ClaudeCodePluginRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustClaudeCodePluginRepository, client)

    async def record_by_name(self, name: str, *, use_writer: bool = False) -> "LiteLLM_ClaudeCodePluginTable | None":
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        row: Final = await self._repository.record_by_name(name, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ClaudeCodePluginTable, row)

    async def records_by_enabled(
        self, enabled: bool, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ClaudeCodePluginTable"]:
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        rows: Final = await self._repository.records_by_enabled(enabled, use_writer=use_writer)
        return [LiteLLM_ClaudeCodePluginTable.model_validate_json(row) for row in rows]
