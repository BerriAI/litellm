from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustClaudeCodePluginDownloadRepository


class ClaudeCodePluginDownloadRowsRepository:
    async def count_records_by_plugin_id(self, plugin_id: str, *, use_writer: bool = False) -> int:
        return await rust_database.required_repository(
            RustClaudeCodePluginDownloadRepository
        ).count_records_by_plugin_id(plugin_id, use_writer=use_writer)
