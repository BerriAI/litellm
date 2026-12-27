from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustClaudeCodePluginRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ClaudeCodePluginTable


class ClaudeCodePluginRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustClaudeCodePluginRepository, client)

    async def record_by_name(self, name: str, *, use_writer: bool = False) -> "LiteLLM_ClaudeCodePluginTable | None":
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        row: Final = await self._repository.record_by_name(name, use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.decode(LiteLLM_ClaudeCodePluginTable, row)

    async def records_by_enabled(
        self, enabled: bool, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ClaudeCodePluginTable"]:
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        rows: Final = await self._repository.records_by_enabled(
            enabled, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ClaudeCodePluginTable.model_validate_json(row) for row in rows]

    async def delete_by_name(self, name: str) -> "LiteLLM_ClaudeCodePluginTable | None":
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        stored: Final = await self._repository.delete_by_name(name)
        return rust_database.decode(LiteLLM_ClaudeCodePluginTable, stored)

    async def update_enabled_and_updated_at_by_name(
        self, name: str, enabled: bool, updated_at: datetime | None
    ) -> "LiteLLM_ClaudeCodePluginTable | None":
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        stored: Final = await self._repository.update_enabled_and_updated_at_by_name(
            name, enabled, rust_database.utc(updated_at) if updated_at is not None else None
        )
        return rust_database.decode(LiteLLM_ClaudeCodePluginTable, stored)

    async def update_rows_manifest_json_and_updated_at_by_id_and_updated_at(
        self, id_value: str, updated_at: datetime | None, manifest_json: str | None, new_updated_at: datetime | None
    ) -> int:
        return await self._repository.update_rows_manifest_json_and_updated_at_by_id_and_updated_at(
            id_value,
            rust_database.utc(updated_at) if updated_at is not None else None,
            manifest_json,
            rust_database.utc(new_updated_at) if new_updated_at is not None else None,
        )

    async def plugin_download_counts(
        self, plugin_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.plugin_download_counts(
            list(plugin_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def increment_anonymous_downloads(self, plugin_id: str) -> int:
        return await self._repository.increment_anonymous_downloads(plugin_id)

    async def lock_publication(self, name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_publication(name)
        return rust_database.raw_rows(stored)

    async def publish_plugin(self, values: Mapping[str, object]) -> "LiteLLM_ClaudeCodePluginTable":
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        stored: Final = await self._repository.publish_plugin(
            encode_fields(
                values, ("version", "description", "manifest_json", "files_json", "updated_at", "name", "created_by")
            )
        )
        return LiteLLM_ClaudeCodePluginTable.model_validate_json(stored)

    async def update_publication(
        self, record_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_ClaudeCodePluginTable | None":
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        stored: Final = await self._repository.update_publication(
            record_id, encode_fields(changes, ("version", "description", "manifest_json", "files_json", "updated_at"))
        )
        return rust_database.decode(LiteLLM_ClaudeCodePluginTable, stored)

    async def plugin_metadata(
        self, enabled: bool | None, after: str | None, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ClaudeCodePluginTable]":
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        stored: Final = await self._repository.plugin_metadata(
            enabled, after, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ClaudeCodePluginTable.model_validate_json(row) for row in stored]

    async def visible_plugins(
        self, sees_private: bool, granted: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ClaudeCodePluginTable]":
        from prisma.models import LiteLLM_ClaudeCodePluginTable

        stored: Final = await self._repository.visible_plugins(
            sees_private, list(granted), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ClaudeCodePluginTable.model_validate_json(row) for row in stored]
