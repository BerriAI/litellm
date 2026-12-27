from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustClaudeCodePluginDownloadRepository


class ClaudeCodePluginDownloadRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustClaudeCodePluginDownloadRepository, client)

    async def count_records_by_plugin_id(self, plugin_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_records_by_plugin_id(
            plugin_id, use_writer=rust_database.read_from_writer(use_writer)
        )
