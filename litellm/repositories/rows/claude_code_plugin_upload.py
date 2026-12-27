from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustClaudeCodePluginUploadRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ClaudeCodePluginUpload


class ClaudeCodePluginUploadRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustClaudeCodePluginUploadRepository, client)

    async def upload_archive(self, plugin_name: str, content: bytes) -> None:
        await self._repository.upload_archive(plugin_name, content)

    async def replace_archive(self, plugin_name: str, content: bytes) -> None:
        await self._repository.replace_archive(plugin_name, content)

    async def record_by_plugin_name(
        self, plugin_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_ClaudeCodePluginUpload | None":
        from prisma.models import LiteLLM_ClaudeCodePluginUpload

        stored: Final = await self._repository.record_by_plugin_name(
            plugin_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ClaudeCodePluginUpload, stored)

    async def remove_archive(self, plugin_name: str) -> int:
        return await self._repository.remove_archive(plugin_name)

    async def active_archive(
        self, name: str, plugin_id: str, manifest: str | None, enabled: bool, *, use_writer: bool = False
    ) -> "LiteLLM_ClaudeCodePluginUpload | None":
        from prisma.models import LiteLLM_ClaudeCodePluginUpload

        stored: Final = await self._repository.active_archive(
            name, plugin_id, manifest, enabled, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ClaudeCodePluginUpload, stored)
