from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustClaudeCodePluginVersionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ClaudeCodePluginVersion


class ClaudeCodePluginVersionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustClaudeCodePluginVersionRepository, client)

    async def snapshot_plugin(self, values: Mapping[str, object], content: bytes | None) -> None:
        await self._repository.snapshot_plugin(
            encode_fields(
                values,
                (
                    "plugin_id",
                    "version",
                    "description",
                    "manifest_json",
                    "published_at",
                    "published_by",
                    "archive_available",
                ),
            ),
            content,
        )

    async def published_snapshot_count(self, plugin_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.published_snapshot_count(
            plugin_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def published_version(self, plugin_id: str, enabled: bool, version_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.published_version(plugin_id, enabled, version_id)
        return rust_database.raw_rows(stored, timestamp_columns=("published_at",))

    async def published_versions(
        self, plugin_id: str, enabled: bool, page_size: int, page_offset: int
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.published_versions(plugin_id, enabled, page_size, page_offset)
        return rust_database.raw_rows(stored, timestamp_columns=("published_at",))

    async def archive_version(
        self, version_id: str, plugin_id: str, enabled: bool, *, use_writer: bool = False
    ) -> "LiteLLM_ClaudeCodePluginVersion | None":
        from prisma.models import LiteLLM_ClaudeCodePluginVersion

        stored: Final = await self._repository.archive_version(
            version_id, plugin_id, enabled, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ClaudeCodePluginVersion, stored)
